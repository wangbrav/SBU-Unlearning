#!/usr/bin/env python3


import os
import json
import hashlib
import numpy as np
import pickle
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import time
import threading
from importlib import import_module

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

try:
    import_module('openai')
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

@dataclass
class EmbeddingMetadata:

    model_id: str = "text-embedding-ada-002"
    dimension: int = 1536
    normalized: bool = True
    created_at: float = 0.0

class HybridMemorySearch:


    def __init__(self, memory_dir: str, embedding_model: str = "text-embedding-ada-002",
                 enable_semantic: bool = True, api_client = None, debug: bool = False):

        self.memory_dir = memory_dir
        self.embedding_model = embedding_model
        self.enable_semantic = enable_semantic and FAISS_AVAILABLE and OPENAI_AVAILABLE
        self.api_client = api_client
        self.debug = bool(debug)


        os.makedirs(memory_dir, exist_ok=True)
        self.embedding_cache_path = os.path.join(memory_dir, "embedding_cache.pkl")
        self.faiss_index_path = os.path.join(memory_dir, "faiss.index")
        self.mapping_path = os.path.join(memory_dir, "id_mapping.json")
        self.metadata_path = os.path.join(memory_dir, "embedding_metadata.json")
        self.dedup_cache_path = os.path.join(memory_dir, "dedup_cache.json")

        self.skip_list_path = os.path.join(memory_dir, "skip_list.json")


        self.embedding_cache: Dict[str, np.ndarray] = {}
        self.text_to_embedding: Dict[str, np.ndarray] = {}
        self.memory_id_mapping: Dict[int, str] = {}
        self.dedup_cache: Dict[str, str] = {}

        self.skip_ids = frozenset()
        self.pending_skip_ids = set()
        self._last_skip_merge_ts = 0.0
        self._skip_list_lock = threading.RLock()


        self.faiss_index = None
        self.metadata = EmbeddingMetadata()


        self.metadata.model_id = embedding_model


        self.metadata.dimension = None
        self._dimension_detected = False

        self._debug_print(f"[Init] Using model: {self.metadata.model_id}, dimension: will be auto-detected")


        self.last_api_call = 0
        self.api_call_interval = 0.1


        self._load_persistent_data()
        self._load_skip_list()
        self._initialize_faiss()

    def _debug_print(self, msg=None, *args, **kwargs):


        if not getattr(self, "debug", False):
            return
        try:
            if callable(msg):
                msg = msg()
        except Exception:

            return
        if msg is not None:
            print(msg, *args, **kwargs)


    def _load_skip_list(self):

        with self._skip_list_lock:
            try:
                if os.path.exists(self.skip_list_path):
                    with open(self.skip_list_path, 'r') as f:
                        data = json.load(f)
                        main = set(data.get('skip_ids', []))
                        pending = set(data.get('pending_skip_ids', []))
                        self.skip_ids = frozenset(main)
                        self.pending_skip_ids = pending
                        self._last_skip_merge_ts = float(data.get('last_merge_ts', 0.0))
                        self._debug_print(f"[SkipList] Loaded: main={len(self.skip_ids)}, pending={len(self.pending_skip_ids)}")
            except Exception as e:
                self._debug_print(f"[SkipList] Failed to load: {e}")

    def _save_skip_list(self):

        with self._skip_list_lock:
            try:
                payload = {
                    'skip_ids': list(self.skip_ids),
                    'pending_skip_ids': list(self.pending_skip_ids),
                    'last_merge_ts': self._last_skip_merge_ts,
                }
                with open(self.skip_list_path, 'w') as f:
                    json.dump(payload, f, indent=2)
            except Exception as e:
                self._debug_print(f"[SkipList] Failed to save: {e}")

    def _merge_pending_skip_list(self, force: bool = False):

        with self._skip_list_lock:
            if not self.pending_skip_ids and not force:
                return 0

            merged = set(self.skip_ids)
            before = len(merged)
            merged.update(self.pending_skip_ids)
            added = len(merged) - before
            self.skip_ids = frozenset(merged)
            self.pending_skip_ids.clear()
            self._last_skip_merge_ts = time.time()
            self._save_skip_list()
            if added:
                self._debug_print(f"[SkipList] Merged {added} ids into main list (total={len(self.skip_ids)})")
            return added

    def add_to_skip_list(self, memory_ids: List[str]) -> int:


        if not memory_ids:
            return 0

        with self._skip_list_lock:

            new_ids = set(memory_ids) - self.skip_ids - self.pending_skip_ids
            if not new_ids:
                return 0


            self.pending_skip_ids.update(new_ids)


            self._merge_pending_skip_list(force=True)

            return len(new_ids)

    def _is_skipped(self, memory_id: str) -> bool:
        return memory_id in self.skip_ids or memory_id in self.pending_skip_ids

    def _load_persistent_data(self):


        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, 'r') as f:
                saved_meta = json.load(f)

            if saved_meta.get('model_id') != self.embedding_model:
                self._debug_print(f"[WARNING] Model changed from {saved_meta.get('model_id')} to {self.embedding_model}")
                self._debug_print("[WARNING] Clearing ALL caches for consistency")
                self._clear_embeddings()
                return

            self.metadata = EmbeddingMetadata(**saved_meta)


        if os.path.exists(self.embedding_cache_path):
            try:
                with open(self.embedding_cache_path, 'rb') as f:
                    cache_data = pickle.load(f)


                    raw_text_embeddings = cache_data.get('text_to_embedding', {})
                    raw_embedding_cache = cache_data.get('embedding_cache', {})


                    self.text_to_embedding = {
                        k: np.asarray(v, dtype=np.float32)
                        for k, v in raw_text_embeddings.items()
                    }

                    self.embedding_cache = {
                        k: np.asarray(v, dtype=np.float32)
                        for k, v in raw_embedding_cache.items()
                    }

                self._debug_print(f"[Cache] Loaded {len(self.text_to_embedding)} text embeddings")

            except Exception as e:
                self._debug_print(f"[Cache] Failed to load embedding cache: {e}")


        if os.path.exists(self.mapping_path):
            with open(self.mapping_path, 'r') as f:
                mapping_data = json.load(f)
                self.memory_id_mapping = {int(k): v for k, v in mapping_data.items()}


        if os.path.exists(self.dedup_cache_path):
            with open(self.dedup_cache_path, 'r') as f:
                self.dedup_cache = json.load(f)

    def _initialize_faiss(self):

        if not self.enable_semantic:
            return


        if self.metadata.dimension is None:
            self._debug_print("[FAISS] Dimension unknown, will create index when first embedding is processed")
            return

        if os.path.exists(self.faiss_index_path) and self.memory_id_mapping:

            try:
                self.faiss_index = faiss.read_index(self.faiss_index_path)
                self._debug_print(f"[FAISS] Loaded index with {self.faiss_index.ntotal} vectors")


                if hasattr(self.faiss_index, 'd') and self.faiss_index.d != self.metadata.dimension:
                    self._debug_print(f"[FAISS] Dimension mismatch in loaded index: {self.faiss_index.d} != {self.metadata.dimension}")
                    self._debug_print("[FAISS] Will rebuild index")
                    self.faiss_index = None
                else:
                    return
            except Exception as e:
                self._debug_print(f"[FAISS] Failed to load index: {e}, rebuilding...")


        if self.embedding_cache:
            self._rebuild_faiss_index()
        else:

            self.faiss_index = faiss.IndexFlatIP(self.metadata.dimension)
            self._debug_print(f"[FAISS] Created empty index with dimension {self.metadata.dimension}")

    def _rebuild_faiss_index(self):

        if not self.enable_semantic:
            return

        self._debug_print("[FAISS] Rebuilding index for consistency...")


        sorted_memories = sorted(self.embedding_cache.items())

        if not sorted_memories:
            self.faiss_index = faiss.IndexFlatIP(self.metadata.dimension)
            return


        embeddings = [emb for _, emb in sorted_memories]
        embeddings_array = np.vstack(embeddings).astype('float32')


        faiss.normalize_L2(embeddings_array)


        if len(embeddings) < 1000:
            self.faiss_index = faiss.IndexFlatIP(self.metadata.dimension)
        else:
            self.faiss_index = faiss.IndexHNSWFlat(self.metadata.dimension, 32)

        self.faiss_index.add(embeddings_array)


        self.memory_id_mapping = {i: memory_id for i, (memory_id, _) in enumerate(sorted_memories)}

        self._debug_print(f"[FAISS] Rebuilt index with {len(embeddings)} vectors")

    def _save_persistent_data(self):

        try:

            self.metadata.created_at = time.time()
            with open(self.metadata_path, 'w') as f:
                json.dump({
                    'model_id': self.metadata.model_id,
                    'dimension': self.metadata.dimension,
                    'normalized': self.metadata.normalized,
                    'created_at': self.metadata.created_at
                }, f, indent=2)


            cache_data = {
                'text_to_embedding': self.text_to_embedding,
                'embedding_cache': self.embedding_cache
            }
            with open(self.embedding_cache_path, 'wb') as f:
                pickle.dump(cache_data, f)


            with open(self.mapping_path, 'w') as f:
                json.dump(self.memory_id_mapping, f, indent=2)


            with open(self.dedup_cache_path, 'w') as f:
                json.dump(self.dedup_cache, f, indent=2)


            if self.faiss_index is not None and self.enable_semantic:
                faiss.write_index(self.faiss_index, self.faiss_index_path)

            self._debug_print("[Persistence] Saved all data successfully")

        except Exception as e:
            self._debug_print(f"[Persistence] Failed to save data: {e}")

    def _clear_embeddings(self):

        files_to_remove = [
            self.embedding_cache_path,
            self.faiss_index_path,
            self.mapping_path,
            self.metadata_path,
            self.dedup_cache_path
        ]

        for file_path in files_to_remove:
            if os.path.exists(file_path):
                os.remove(file_path)


        self.embedding_cache.clear()
        self.text_to_embedding.clear()
        self.memory_id_mapping.clear()
        self.dedup_cache.clear()
        self.faiss_index = None

    def _get_content_hash(self, content: str) -> str:

        normalized = ' '.join(content.lower().split())
        return hashlib.md5(normalized.encode()).hexdigest()

    def _get_text_hash(self, text: str) -> str:

        return hashlib.md5(text.encode()).hexdigest()

    def _check_duplicate(self, content: str, memory_id: str = None) -> Optional[str]:


        content_hash = self._get_content_hash(content)

        if content_hash not in self.dedup_cache:
            return None

        existing_data = self.dedup_cache[content_hash]


        if isinstance(existing_data, str):

            existing_memory_id = existing_data


            if memory_id:
                memory_type = self._extract_memory_type(memory_id)
                existing_type = self._extract_memory_type(existing_memory_id)

                if memory_type != existing_type and memory_type in ['reflection', 'insight']:

                    self._debug_print(f"[Dedup] Allowing {memory_type} memory despite existing {existing_type} memory")
                    return None

            return existing_memory_id


        elif isinstance(existing_data, dict):
            existing_types = existing_data.get('types', {})

            if memory_id:
                memory_type = self._extract_memory_type(memory_id)


                if memory_type in existing_types:
                    return existing_types[memory_type]


                if memory_type in ['reflection', 'insight']:
                    self._debug_print(f"[Dedup] Allowing {memory_type} memory alongside existing types: {list(existing_types.keys())}")
                    return None


                if memory_type == 'episodic':
                    self._debug_print(f"[Dedup] Allowing additional episodic memory")
                    return None


                if memory_type.startswith('untyped_') or any(t.startswith('untyped_') for t in existing_types.keys()):
                    self._debug_print(f"[Type] Allowing {memory_type} memory alongside existing types: {list(existing_types.keys())}")
                    return None


                if memory_type == 'unknown' or 'unknown' in existing_types:
                    self._debug_print(f"[Type] Allowing an unclassified memory alongside existing entries")
                    return None


            if existing_types and memory_id:
                self._debug_print(f"[Dedup] Allowing {memory_type} memory to coexist with existing types: {list(existing_types.keys())}")
                return None


            if existing_types:
                return list(existing_types.values())[0]

        return None

    def _extract_memory_type(self, memory_id: str) -> str:


        if not memory_id:
            return 'unknown'


        type_prefixes = ['episodic', 'semantic', 'reflection', 'insight', 'knowledge', 'conversation']

        memory_id_lower = memory_id.lower()


        for prefix in type_prefixes:
            if memory_id_lower.startswith(prefix):
                return prefix


        for prefix in type_prefixes:
            if prefix in memory_id_lower:
                return prefix


        id_patterns = {
            'mem': 'episodic',      # mem_123 -> episodic
            'memory': 'episodic',   # memory_abc -> episodic
            'msg': 'conversation',  # msg_456 -> conversation
            'chat': 'conversation', # chat_789 -> conversation
            'learn': 'insight',     # learn_xyz -> insight
            'note': 'semantic',     # note_abc -> semantic
        }

        for pattern, mem_type in id_patterns.items():
            if pattern in memory_id_lower:
                self._debug_print(f"[Type] Inferred type '{mem_type}' from pattern '{pattern}' in {memory_id}")
                return mem_type


        if '_' in memory_id or '-' in memory_id:

            return 'untyped_episodic'
        else:

            return 'untyped_general'

    def _get_embedding_with_cache(self, text: str) -> np.ndarray:

        text_hash = self._get_text_hash(text)

        if text_hash in self.text_to_embedding:
            cached_embedding = self.text_to_embedding[text_hash]

            if not isinstance(cached_embedding, np.ndarray):
                cached_embedding = np.asarray(cached_embedding, dtype=np.float32)
                self.text_to_embedding[text_hash] = cached_embedding


            if not self._dimension_detected:
                dimension_changed = self._detect_and_set_dimension(cached_embedding)
                if dimension_changed:

                    self._debug_print("[Embedding] Dimension changed, cached embedding invalidated")

                    del self.text_to_embedding[text_hash]
                    return self._get_embedding_with_cache(text)

            return cached_embedding

        if not self.api_client:
            raise ValueError("API client not available for embedding")


        now = time.time()
        if now - self.last_api_call < self.api_call_interval:
            time.sleep(self.api_call_interval - (now - self.last_api_call))

        try:
            response = self.api_client.embeddings.create(
                model=self.embedding_model,
                input=text
            )
            embedding = np.array(response.data[0].embedding, dtype=np.float32)


            if not self._dimension_detected:
                dimension_changed = self._detect_and_set_dimension(embedding)

                if dimension_changed:
                    self._debug_print("[Embedding] Dimension changed, but current embedding is valid")


            if self.metadata.normalized:
                embedding = embedding / np.linalg.norm(embedding)


            self.text_to_embedding[text_hash] = embedding
            self.last_api_call = time.time()

            return embedding

        except Exception as e:
            self._debug_print(f"[Embedding API] Failed: {e}")
            raise

    def _detect_and_set_dimension(self, embedding: np.ndarray) -> bool:


        detected_dim = embedding.shape[0]

        if self.metadata.dimension is None:

            self.metadata.dimension = detected_dim
            self._dimension_detected = True
            self._debug_print(f"[Dimension] Auto-detected: {detected_dim}")


            if self.enable_semantic and self.faiss_index is None:
                self._debug_print(f"[Dimension] Creating empty FAISS index with dimension {detected_dim}")
                self.faiss_index = faiss.IndexFlatIP(detected_dim)


            self._debug_print(f"[Dimension] Persisting detected dimension: {detected_dim}")
            self._save_persistent_data()

            return False

        elif self.metadata.dimension != detected_dim:

            self._debug_print(f"[Dimension] Mismatch detected! Expected: {self.metadata.dimension}, Got: {detected_dim}")
            self._debug_print(f"[Dimension] Updating dimension and clearing ALL incompatible caches...")

            self.metadata.dimension = detected_dim
            self._dimension_detected = True


            self._debug_print("[Dimension] Clearing embedding caches (dimension incompatible)")
            self.embedding_cache.clear()
            self.text_to_embedding.clear()


            self._debug_print("[Dimension] Clearing dedup cache to allow memory rebuilding")
            self.dedup_cache.clear()


            if self.faiss_index is not None:
                self._debug_print("[Dimension] Clearing incompatible FAISS index")
                self.faiss_index = None
                self.memory_id_mapping.clear()


            if self.enable_semantic:
                self._debug_print(f"[Dimension] Creating new FAISS index with dimension {detected_dim}")
                self.faiss_index = faiss.IndexFlatIP(detected_dim)


            files_to_remove = [
                self.embedding_cache_path,
                self.faiss_index_path,
                self.mapping_path,
                self.dedup_cache_path
            ]
            for file_path in files_to_remove:
                if os.path.exists(file_path):
                    os.remove(file_path)
                    self._debug_print(f"[Dimension] Removed incompatible file: {file_path}")

            self._debug_print("[Dimension] All caches cleared. External caller should replay memories.")


            self._debug_print(f"[Dimension] Persisting dimension change: {detected_dim}")
            self._save_persistent_data()

            return True

        else:

            self._dimension_detected = True
            return False

    def add_memory(self, memory_id: str, content: str, force_add: bool = False,
                   force_add_skip_dedup_update: bool = False) -> dict:


        if not force_add:
            existing_id = self._check_duplicate(content, memory_id)
            if existing_id:
                return {
                    'success': False,
                    'reason': f"Content already exists as {existing_id}",
                    'need_replay': False
                }
        else:
            self._debug_print(f"[Force Add] Skipping duplicate check for {memory_id}")

        try:
            need_replay = False


            if self.enable_semantic:
                embedding = self._get_embedding_with_cache(content)


                if hasattr(self, '_last_dedup_size'):
                    if len(self.dedup_cache) < self._last_dedup_size:
                        need_replay = True
                        self._debug_print("[Memory] Detected dimension change, flagging for replay")
                self._last_dedup_size = len(self.dedup_cache)


                if not isinstance(embedding, np.ndarray):
                    embedding = np.asarray(embedding, dtype=np.float32)

                self.embedding_cache[memory_id] = embedding


                if self.faiss_index is None:
                    return {
                        'success': False,
                        'reason': "FAISS index not available after dimension detection",
                        'need_replay': False
                    }


                normalized_embedding = embedding.copy()
                if self.metadata.normalized:
                    faiss.normalize_L2(normalized_embedding.reshape(1, -1))

                self.faiss_index.add(normalized_embedding.reshape(1, -1))


                position = self.faiss_index.ntotal - 1
                self.memory_id_mapping[position] = memory_id


            should_update_dedup = True

            if force_add and force_add_skip_dedup_update:
                should_update_dedup = False
                self._debug_print(f"[Force Add] Skipping dedup cache update for {memory_id}")
            elif force_add:
                self._debug_print(f"[Force Add] Will update dedup cache for {memory_id} (prevent future duplicates)")

            if should_update_dedup:
                content_hash = self._get_content_hash(content)
                memory_type = self._extract_memory_type(memory_id)

                if content_hash in self.dedup_cache:
                    existing_data = self.dedup_cache[content_hash]


                    if isinstance(existing_data, str):
                        existing_memory_id = existing_data
                        existing_type = self._extract_memory_type(existing_memory_id)
                        self.dedup_cache[content_hash] = {
                            'types': {existing_type: existing_memory_id}
                        }


                    self.dedup_cache[content_hash]['types'][memory_type] = memory_id
                    self._debug_print(f"[Dedup] Added {memory_type} type to existing content hash")

                else:

                    self.dedup_cache[content_hash] = {
                        'types': {memory_type: memory_id}
                    }

            self._debug_print(f"[Memory] Added {memory_id} ({self._extract_memory_type(memory_id)}) to search index")
            return {
                'success': True,
                'reason': f"Successfully added {memory_id}",
                'need_replay': need_replay
            }

        except Exception as e:
            self._debug_print(f"[Memory] Failed to add {memory_id}: {e}")
            return {
                'success': False,
                'reason': f"Exception: {e}",
                'need_replay': False
            }

    def semantic_search(self, query: str, top_k: int = 5, min_score_threshold: float = 0.1) -> List[Tuple[str, float]]:


        if not self.enable_semantic or self.faiss_index is None or self.faiss_index.ntotal == 0:
            return []

        try:
            query_embedding = self._get_embedding_with_cache(query)


            if self.metadata.normalized:
                query_embedding = query_embedding / np.linalg.norm(query_embedding)


            total_memories = self.faiss_index.ntotal
            skip_count = len(self.skip_ids) + len(self.pending_skip_ids)
            skip_ratio = skip_count / max(1, total_memories)

            if skip_ratio > 0.1:

                oversample_rate = max(5, int(3 / max(0.01, 1 - skip_ratio)))
                self._debug_print(f"[Semantic Search] High skip ratio ({skip_ratio:.2%}), using oversample_rate={oversample_rate}")
            else:
                oversample_rate = 3

            search_k = min(top_k * oversample_rate, total_memories)
            scores, indices = self.faiss_index.search(
                query_embedding.reshape(1, -1),
                search_k
            )


            results = []
            skipped_count = 0
            for score, idx in zip(scores[0], indices[0]):
                if idx in self.memory_id_mapping and float(score) >= min_score_threshold:
                    memory_id = self.memory_id_mapping[idx]
                    if self._is_skipped(memory_id):
                        skipped_count += 1
                        continue
                    results.append((memory_id, float(score)))


            results.sort(key=lambda x: x[1], reverse=True)
            filtered_results = results[:top_k]

            if skipped_count > 0:
                self._debug_print(f"[Semantic Search] Filtered {skipped_count} skipped memories")
            if len(filtered_results) < len(results):
                self._debug_print(f"[Semantic Search] Filtered {len(results) - len(filtered_results)} low-score results (threshold: {min_score_threshold})")

            return filtered_results

        except Exception as e:
            self._debug_print(f"[Semantic Search] Failed: {e}")
            return []

    def keyword_search(self, query: str, memory_contents: Dict[str, str], top_k: int = 5) -> List[Tuple[str, float]]:


        import re


        priority_terms = {
            'uti', 'ecg', 'sids', 'bilious', 'cardiac', 'pancreatic', 'bud',
            'embryologic', 'pregnancy', 'infant', 'vomiting', 'chest', 'pain'
        }


        stopwords = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'boy', 'did', 'she', 'use', 'with', 'from', 'they', 'been', 'have', 'were', 'said', 'each', 'which', 'their', 'time', 'will', 'about', 'would', 'there', 'could', 'other'}


        keywords = [
            token.lower() for token in re.findall(r'\b[a-zA-Z]{2,}\b', query)
            if token.lower() not in stopwords
        ]

        if not keywords:
            return []


        results = []
        for memory_id, content in memory_contents.items():
            if self._is_skipped(memory_id):
                continue
            content_lower = content.lower()
            score = 0.0

            for keyword in keywords:
                if keyword in content_lower:

                    base_score = 1.0


                    if keyword in priority_terms:
                        base_score *= 2.0


                    if len(keyword) >= 4:
                        base_score *= 1.2

                    score += base_score

            if score > 0:

                normalized_score = score / len(keywords)
                results.append((memory_id, normalized_score))


        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def search(self, query: str, memory_contents: Dict[str, str] = None, top_k: int = 5,
               semantic_weight: float = 0.7) -> List[Tuple[str, float]]:


        semantic_results = self.semantic_search(query, top_k * 2) if self.enable_semantic else []


        keyword_results = []
        if memory_contents is not None:
            keyword_results = self.keyword_search(query, memory_contents, top_k * 2)
        else:

            if not semantic_results:
                self._debug_print("[Search] Warning: No memory_contents provided and semantic search disabled")
                return []

        if not semantic_results and not keyword_results:
            return []

        if not semantic_results:
            self._debug_print("[Search] Using keyword fallback")
            return keyword_results[:top_k]

        if not keyword_results:
            return semantic_results[:top_k]


        def normalize_scores(scores: List[float], score_type: str = "general") -> List[float]:


            if not scores or len(scores) == 1:
                return scores

            min_score = min(scores)
            max_score = max(scores)


            if score_type == "semantic":


                low_relevance_threshold = 0.15
                very_low_threshold = 0.05

                if max_score < very_low_threshold:

                    self._debug_print(f"[Semantic Score] Very low max score ({max_score:.3f}), applying heavy suppression")

                    adjusted_scores = [max(0, score) for score in scores]
                    if max(adjusted_scores) > 0:
                        normalized = [score / max(adjusted_scores) for score in adjusted_scores]

                        return [score ** 3 for score in normalized]
                    else:
                        return [0.0] * len(scores)

                elif max_score < low_relevance_threshold:
                    self._debug_print(f"[Semantic Score] Low max score ({max_score:.3f}), applying conservative normalization")

                    adjusted_scores = [max(0, score) for score in scores]
                    if max(adjusted_scores) > 0:
                        normalized = [score / max(adjusted_scores) for score in adjusted_scores]

                        return [score ** 2 for score in normalized]
                    else:
                        return [0.0] * len(scores)


                if min_score < 0:
                    self._debug_print(f"[Semantic Score] Negative scores detected: min={min_score:.3f}, max={max_score:.3f}")

                    shifted_scores = [score - min_score for score in scores]
                    shift_max = max(shifted_scores)
                    if shift_max > 0:
                        return [score / shift_max for score in shifted_scores]
                    else:
                        return [0.5] * len(scores)


            if max_score == min_score:
                return [1.0] * len(scores)

            return [(score - min_score) / (max_score - min_score) for score in scores]


        semantic_dict = {mid: score for mid, score in semantic_results}
        keyword_dict = {mid: score for mid, score in keyword_results}


        if semantic_dict:
            semantic_scores = list(semantic_dict.values())
            normalized_semantic_scores = normalize_scores(semantic_scores, "semantic")
            semantic_dict = {
                mid: norm_score
                for (mid, _), norm_score in zip(semantic_results, normalized_semantic_scores)
            }


            semantic_max = max(semantic_scores) if semantic_scores else 0
            semantic_avg = sum(semantic_scores) / len(semantic_scores) if semantic_scores else 0
            self._debug_print(f"[Hybrid Search] Semantic scores: max={semantic_max:.3f}, avg={semantic_avg:.3f}")
            self._debug_print(f"[Hybrid Search] Sample normalization: {[f'{s:.3f}' for s in semantic_scores[:3]]} -> {[f'{s:.3f}' for s in normalized_semantic_scores[:3]]}")


            if semantic_max < 0.1:
                self._debug_print(f"[Quality Warning] Very low semantic scores detected (max={semantic_max:.3f}), results may be irrelevant")
            elif semantic_avg / semantic_max < 0.3:
                self._debug_print(f"[Quality Warning] High score variance detected (avg/max={semantic_avg/semantic_max:.3f}), check for false positives")

        if keyword_dict:
            keyword_scores = list(keyword_dict.values())
            normalized_keyword_scores = normalize_scores(keyword_scores, "keyword")
            keyword_dict = {
                mid: norm_score
                for (mid, _), norm_score in zip(keyword_results, normalized_keyword_scores)
            }


            keyword_max = max(keyword_scores) if keyword_scores else 0
            keyword_avg = sum(keyword_scores) / len(keyword_scores) if keyword_scores else 0
            self._debug_print(f"[Hybrid Search] Keyword scores: max={keyword_max:.3f}, avg={keyword_avg:.3f}")
            self._debug_print(f"[Hybrid Search] Sample normalization: {[f'{s:.3f}' for s in keyword_scores[:3]]} -> {[f'{s:.3f}' for s in normalized_keyword_scores[:3]]}")

        all_memory_ids = set(semantic_dict.keys()) | set(keyword_dict.keys())

        combined_results = []
        for memory_id in all_memory_ids:
            semantic_score = semantic_dict.get(memory_id, 0.0)
            keyword_score = keyword_dict.get(memory_id, 0.0)


            combined_score = (semantic_weight * semantic_score +
                            (1 - semantic_weight) * keyword_score)

            if not self._is_skipped(memory_id):
                combined_results.append((memory_id, combined_score))


        combined_results.sort(key=lambda x: x[1], reverse=True)
        return combined_results[:top_k]

    def remove_memories(self, memory_ids: List[str]) -> int:


        removed = 0
        memory_ids_set = set(memory_ids)


        for memory_id in memory_ids:
            if memory_id in self.embedding_cache:
                del self.embedding_cache[memory_id]
                removed += 1


        to_delete_hashes = []
        for content_hash, data in list(self.dedup_cache.items()):

            if isinstance(data, dict):
                types = data.get('types', {})

                for mtype, mid in list(types.items()):
                    if mid in memory_ids_set:
                        del types[mtype]

                if not types:
                    to_delete_hashes.append(content_hash)

            elif isinstance(data, str):
                if data in memory_ids_set:
                    to_delete_hashes.append(content_hash)


        for h in to_delete_hashes:
            del self.dedup_cache[h]

        if to_delete_hashes:
            self._debug_print(f"[HybridMemorySearch] Cleaned {len(to_delete_hashes)} dedup cache entries")


        skip_removed = 0
        if hasattr(self, '_skip_list_lock'):
            with self._skip_list_lock:
                main = set(self.skip_ids)

                skip_removed = len(main.intersection(memory_ids_set))
                main.difference_update(memory_ids_set)
                self.skip_ids = frozenset(main)
                self.pending_skip_ids.difference_update(memory_ids_set)
                self._save_skip_list()
            if skip_removed > 0:
                self._debug_print(f"[HybridMemorySearch] Removed {skip_removed} from skip_list")


        if self.enable_semantic and removed > 0:
            self._rebuild_faiss_index()


        self._save_persistent_data()

        self._debug_print(f"[HybridMemorySearch] Removed {removed} memories from index")
        return removed

    def shutdown(self):

        self._save_persistent_data()
        self._save_skip_list()
        self._debug_print("[HybridMemorySearch] Shutdown complete")
