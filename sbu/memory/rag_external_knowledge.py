import os
import json
import pickle
import hashlib
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import numpy as np
from pathlib import Path

from sbu.paths import OUTPUT


class DocumentType(Enum):

    TEXT = "text"
    PDF = "pdf"
    HTML = "html"
    MARKDOWN = "markdown"
    JSON = "json"
    CODE = "code"


@dataclass
class Document:

    id: str
    content: str
    source: str
    doc_type: DocumentType
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunks: List['Chunk'] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    embedding: Optional[np.ndarray] = None

    def to_dict(self) -> Dict:

        data = {
            'id': self.id,
            'content': self.content[:1000],
            'source': self.source,
            'doc_type': self.doc_type.value,
            'metadata': self.metadata,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat(),
            'num_chunks': len(self.chunks)
        }
        if self.embedding is not None:
            data['has_embedding'] = True
        return data


@dataclass
class Chunk:

    id: str
    doc_id: str
    content: str
    chunk_index: int
    start_pos: int
    end_pos: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None
    relevance_score: float = 0.0

    def to_dict(self) -> Dict:

        return {
            'id': self.id,
            'doc_id': self.doc_id,
            'content': self.content,
            'chunk_index': self.chunk_index,
            'start_pos': self.start_pos,
            'end_pos': self.end_pos,
            'metadata': self.metadata,
            'relevance_score': self.relevance_score
        }


class TextSplitter:


    def __init__(self,
                 chunk_size: int = 500,
                 chunk_overlap: int = 100,
                 separator: str = "\n"):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator

    def split_text(self, text: str) -> List[Tuple[str, int, int]]:


        chunks = []


        paragraphs = text.split(self.separator)

        current_chunk = ""
        current_start = 0

        for i, para in enumerate(paragraphs):
            if not para.strip():
                continue


            if len(para) > self.chunk_size:

                sentences = self._split_sentences(para)
                for sent in sentences:
                    if len(current_chunk) + len(sent) <= self.chunk_size:
                        current_chunk += sent + " "
                    else:
                        if current_chunk:
                            chunks.append((
                                current_chunk.strip(),
                                current_start,
                                current_start + len(current_chunk)
                            ))
                        current_chunk = sent + " "
                        current_start = current_start + len(current_chunk) - len(sent) - 1
            else:

                if len(current_chunk) + len(para) <= self.chunk_size:
                    current_chunk += para + self.separator
                else:
                    if current_chunk:
                        chunks.append((
                            current_chunk.strip(),
                            current_start,
                            current_start + len(current_chunk)
                        ))
                    current_chunk = para + self.separator
                    current_start = text.find(para, current_start + len(current_chunk))


        if current_chunk:
            chunks.append((
                current_chunk.strip(),
                current_start,
                len(text)
            ))


        if self.chunk_overlap > 0:
            chunks = self._add_overlap(chunks)

        return chunks

    def _split_sentences(self, text: str) -> List[str]:

        import re
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _add_overlap(self, chunks: List[Tuple[str, int, int]]) -> List[Tuple[str, int, int]]:

        overlapped_chunks = []

        for i, (chunk_text, start, end) in enumerate(chunks):
            if i > 0:

                prev_chunk = chunks[i-1][0]
                overlap_text = prev_chunk[-self.chunk_overlap:] if len(prev_chunk) > self.chunk_overlap else prev_chunk
                chunk_text = overlap_text + " " + chunk_text
                start = max(0, start - self.chunk_overlap)

            if i < len(chunks) - 1:

                next_chunk = chunks[i+1][0]
                overlap_text = next_chunk[:self.chunk_overlap] if len(next_chunk) > self.chunk_overlap else next_chunk
                chunk_text = chunk_text + " " + overlap_text
                end = min(end + self.chunk_overlap, chunks[-1][2])

            overlapped_chunks.append((chunk_text, start, end))

        return overlapped_chunks


class VectorStore:


    def __init__(self, dimension: int = 768):
        self.dimension = dimension
        self.vectors = []
        self.metadata = []
        self.index = None

    def add_vectors(self, vectors: List[np.ndarray], metadata: List[Dict]):

        self.vectors.extend(vectors)
        self.metadata.extend(metadata)
        self._rebuild_index()

    def _rebuild_index(self):

        if self.vectors:
            self.index = np.array(self.vectors)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[int, float]]:


        if self.index is None or len(self.index) == 0:
            return []


        query_norm = query_vector / (np.linalg.norm(query_vector) + 1e-10)
        index_norm = self.index / (np.linalg.norm(self.index, axis=1, keepdims=True) + 1e-10)
        similarities = np.dot(index_norm, query_norm)


        top_indices = np.argsort(similarities)[-top_k:][::-1]
        results = [(int(idx), float(similarities[idx])) for idx in top_indices]

        return results

    def get_by_indices(self, indices: List[int]) -> List[Tuple[np.ndarray, Dict]]:

        results = []
        for idx in indices:
            if 0 <= idx < len(self.vectors):
                results.append((self.vectors[idx], self.metadata[idx]))
        return results

    def save(self, path: str):

        data = {
            'vectors': self.vectors,
            'metadata': self.metadata,
            'dimension': self.dimension
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    def load(self, path: str):

        if os.path.exists(path):
            with open(path, 'rb') as f:
                data = pickle.load(f)
                self.vectors = data['vectors']
                self.metadata = data['metadata']
                self.dimension = data['dimension']
                self._rebuild_index()


class Embedder:


    def __init__(self, model_name: str = "default", dimension: int = 768):
        self.model_name = model_name
        self.dimension = dimension


    def encode(self, texts: List[str]) -> List[np.ndarray]:


        vectors = []
        for text in texts:

            np.random.seed(hash(text) % (2**32))
            vector = np.random.randn(self.dimension)

            vector = vector / np.linalg.norm(vector)
            vectors.append(vector)
        return vectors

    def encode_query(self, query: str) -> np.ndarray:

        return self.encode([query])[0]


class Reranker:


    def __init__(self):
        self.weights = {
            'similarity': 0.4,
            'recency': 0.2,
            'relevance': 0.3,
            'importance': 0.1
        }

    def rerank(self,
               chunks: List[Chunk],
               query: str,
               top_k: int = None) -> List[Chunk]:


        scored_chunks = []

        for chunk in chunks:
            score = self._calculate_score(chunk, query)
            chunk.relevance_score = score
            scored_chunks.append((score, chunk))


        scored_chunks.sort(key=lambda x: x[0], reverse=True)


        reranked_chunks = [chunk for _, chunk in scored_chunks]

        if top_k:
            return reranked_chunks[:top_k]
        return reranked_chunks

    def _calculate_score(self, chunk: Chunk, query: str) -> float:

        score = 0.0


        similarity_score = chunk.relevance_score
        score += self.weights['similarity'] * similarity_score


        query_words = set(query.lower().split())
        chunk_words = set(chunk.content.lower().split())
        overlap = len(query_words & chunk_words) / (len(query_words) + 1)
        score += self.weights['relevance'] * overlap


        position_score = 1.0 / (chunk.chunk_index + 1)
        score += self.weights['importance'] * position_score

        return score


class RAGExternalKnowledge:


    def __init__(self, storage_dir: str = str(OUTPUT / "rag_knowledge_base")):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)


        self.text_splitter = TextSplitter(chunk_size=500, chunk_overlap=100)
        self.embedder = Embedder(dimension=768)
        self.vector_store = VectorStore(dimension=768)
        self.reranker = Reranker()


        self.documents: Dict[str, Document] = {}
        self.chunks: Dict[str, Chunk] = {}


        self.config = {
            'chunk_size': 500,
            'chunk_overlap': 100,
            'embedding_dimension': 768,
            'retrieval_top_k': 10,
            'rerank_top_k': 5,
            'min_similarity_threshold': 0.5
        }


        self._load_knowledge_base()

    def add_document(self,
                    content: str,
                    source: str,
                    doc_type: DocumentType = DocumentType.TEXT,
                    metadata: Dict = None) -> str:


        doc_id = hashlib.md5(
            f"{source}_{content[:100]}_{datetime.now().isoformat()}".encode()
        ).hexdigest()[:16]


        document = Document(
            id=doc_id,
            content=content,
            source=source,
            doc_type=doc_type,
            metadata=metadata or {}
        )


        chunks = self._chunk_document(document)
        document.chunks = chunks


        self._embed_document(document)


        self.documents[doc_id] = document


        self._save_knowledge_base()

        return doc_id

    def _chunk_document(self, document: Document) -> List[Chunk]:

        chunks = []


        text_chunks = self.text_splitter.split_text(document.content)

        for i, (chunk_text, start_pos, end_pos) in enumerate(text_chunks):
            chunk_id = f"{document.id}_chunk_{i}"

            chunk = Chunk(
                id=chunk_id,
                doc_id=document.id,
                content=chunk_text,
                chunk_index=i,
                start_pos=start_pos,
                end_pos=end_pos,
                metadata={
                    'source': document.source,
                    'doc_type': document.doc_type.value
                }
            )

            chunks.append(chunk)
            self.chunks[chunk_id] = chunk

        return chunks

    def _embed_document(self, document: Document):


        doc_embedding = self.embedder.encode([document.content[:1000]])[0]
        document.embedding = doc_embedding


        chunk_texts = [chunk.content for chunk in document.chunks]
        if chunk_texts:
            chunk_embeddings = self.embedder.encode(chunk_texts)

            for chunk, embedding in zip(document.chunks, chunk_embeddings):
                chunk.embedding = embedding


                self.vector_store.add_vectors(
                    [embedding],
                    [{'chunk_id': chunk.id, 'doc_id': document.id}]
                )

    def retrieve(self,
                query: str,
                top_k: int = None,
                filter_metadata: Dict = None) -> List[Dict[str, Any]]:


        if top_k is None:
            top_k = self.config['rerank_top_k']


        query_vector = self.embedder.encode_query(query)


        retrieval_results = self.vector_store.search(
            query_vector,
            top_k=self.config['retrieval_top_k']
        )


        retrieved_chunks = []
        for idx, similarity in retrieval_results:
            if similarity < self.config['min_similarity_threshold']:
                continue

            vector, metadata = self.vector_store.get_by_indices([idx])[0]
            chunk_id = metadata['chunk_id']

            if chunk_id in self.chunks:
                chunk = self.chunks[chunk_id]
                chunk.relevance_score = similarity


                if filter_metadata:
                    match = all(
                        chunk.metadata.get(k) == v
                        for k, v in filter_metadata.items()
                    )
                    if not match:
                        continue

                retrieved_chunks.append(chunk)


        reranked_chunks = self.reranker.rerank(
            retrieved_chunks,
            query,
            top_k=top_k
        )


        results = []
        for chunk in reranked_chunks:

            doc = self.documents.get(chunk.doc_id)

            result = {
                'chunk_id': chunk.id,
                'content': chunk.content,
                'relevance_score': chunk.relevance_score,
                'document': {
                    'id': doc.id if doc else None,
                    'source': doc.source if doc else None,
                    'type': doc.doc_type.value if doc else None
                },
                'metadata': chunk.metadata
            }

            results.append(result)

        return results

    def hybrid_search(self,
                     query: str,
                     keyword_weight: float = 0.3,
                     vector_weight: float = 0.7,
                     top_k: int = 5) -> List[Dict[str, Any]]:


        vector_results = self.retrieve(query, top_k=top_k*2)


        keyword_results = self._keyword_search(query, top_k=top_k*2)


        combined_scores = {}
        all_results = {}


        for result in vector_results:
            chunk_id = result['chunk_id']
            combined_scores[chunk_id] = vector_weight * result['relevance_score']
            all_results[chunk_id] = result


        for result in keyword_results:
            chunk_id = result['chunk_id']
            if chunk_id in combined_scores:
                combined_scores[chunk_id] += keyword_weight * result['keyword_score']
            else:
                combined_scores[chunk_id] = keyword_weight * result['keyword_score']
                all_results[chunk_id] = result


        sorted_chunks = sorted(
            combined_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        final_results = []
        for chunk_id, score in sorted_chunks:
            result = all_results[chunk_id]
            result['final_score'] = score
            final_results.append(result)

        return final_results

    def _keyword_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:

        query_words = set(query.lower().split())
        results = []

        for chunk_id, chunk in self.chunks.items():
            chunk_words = set(chunk.content.lower().split())


            intersection = len(query_words & chunk_words)
            union = len(query_words | chunk_words)

            if union > 0:
                score = intersection / union

                if score > 0:
                    doc = self.documents.get(chunk.doc_id)
                    results.append({
                        'chunk_id': chunk_id,
                        'content': chunk.content,
                        'keyword_score': score,
                        'document': {
                            'id': doc.id if doc else None,
                            'source': doc.source if doc else None,
                            'type': doc.doc_type.value if doc else None
                        },
                        'metadata': chunk.metadata
                    })


        results.sort(key=lambda x: x['keyword_score'], reverse=True)

        return results[:top_k]

    def update_document(self, doc_id: str, new_content: str) -> bool:

        if doc_id not in self.documents:
            return False

        document = self.documents[doc_id]


        for chunk in document.chunks:
            if chunk.id in self.chunks:
                del self.chunks[chunk.id]


        document.content = new_content
        document.updated_at = datetime.now()


        chunks = self._chunk_document(document)
        document.chunks = chunks
        self._embed_document(document)


        self._save_knowledge_base()

        return True

    def delete_document(self, doc_id: str) -> bool:

        if doc_id not in self.documents:
            return False

        document = self.documents[doc_id]


        for chunk in document.chunks:
            if chunk.id in self.chunks:
                del self.chunks[chunk.id]


        del self.documents[doc_id]


        self._rebuild_vector_store()


        self._save_knowledge_base()

        return True

    def _rebuild_vector_store(self):

        self.vector_store = VectorStore(dimension=self.config['embedding_dimension'])

        for doc in self.documents.values():
            for chunk in doc.chunks:
                if chunk.embedding is not None:
                    self.vector_store.add_vectors(
                        [chunk.embedding],
                        [{'chunk_id': chunk.id, 'doc_id': doc.id}]
                    )

    def get_statistics(self) -> Dict[str, Any]:

        total_chunks = len(self.chunks)
        total_docs = len(self.documents)

        doc_types = {}
        for doc in self.documents.values():
            doc_type = doc.doc_type.value
            doc_types[doc_type] = doc_types.get(doc_type, 0) + 1

        avg_chunks_per_doc = total_chunks / total_docs if total_docs > 0 else 0

        return {
            'total_documents': total_docs,
            'total_chunks': total_chunks,
            'document_types': doc_types,
            'avg_chunks_per_document': avg_chunks_per_doc,
            'vector_store_size': len(self.vector_store.vectors),
            'embedding_dimension': self.config['embedding_dimension']
        }

    def _save_knowledge_base(self):


        docs_path = self.storage_dir / "documents.json"
        docs_data = {
            doc_id: doc.to_dict()
            for doc_id, doc in self.documents.items()
        }
        with open(docs_path, 'w', encoding='utf-8') as f:
            json.dump(docs_data, f, ensure_ascii=False, indent=2)


        chunks_path = self.storage_dir / "chunks.pkl"
        with open(chunks_path, 'wb') as f:
            pickle.dump(self.chunks, f)


        vectors_path = self.storage_dir / "vectors.pkl"
        self.vector_store.save(str(vectors_path))

    def _load_knowledge_base(self):


        docs_path = self.storage_dir / "documents.json"
        if docs_path.exists():
            with open(docs_path, 'r', encoding='utf-8') as f:
                json.load(f)


        chunks_path = self.storage_dir / "chunks.pkl"
        if chunks_path.exists():
            with open(chunks_path, 'rb') as f:
                self.chunks = pickle.load(f)


        vectors_path = self.storage_dir / "vectors.pkl"
        self.vector_store.load(str(vectors_path))

    def export_to_json(self, output_path: str = None) -> Dict:

        if not output_path:
            output_path = str(self.storage_dir / "knowledge_base_export.json")

        export_data = {
            'metadata': {
                'export_time': datetime.now().isoformat(),
                'statistics': self.get_statistics()
            },
            'documents': [
                doc.to_dict() for doc in self.documents.values()
            ],
            'config': self.config
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)

        return export_data
