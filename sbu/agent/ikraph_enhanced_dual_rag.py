import os
import json
import importlib.util
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum

from sbu.paths import OUTPUT


medrag_utils_path = os.environ.get("MEDRAG_UTILS", "")
MEDRAG_AVAILABLE = False
RetrievalSystem = None

try:
    if os.path.exists(medrag_utils_path):

        spec = importlib.util.spec_from_file_location("medrag_utils", medrag_utils_path)
        if spec and spec.loader:
            medrag_utils_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(medrag_utils_module)
            RetrievalSystem = medrag_utils_module.RetrievalSystem
            MEDRAG_AVAILABLE = True
            print(f"[MedRAG] Successfully loaded from {medrag_utils_path}")
        else:
            print(f"[WARNING] Failed to create module spec for {medrag_utils_path}")
    elif medrag_utils_path:
        print(f"[WARNING] MedRAG utility not found at {medrag_utils_path}")
    else:
        print("[WARNING] MedRAG is unavailable because MEDRAG_UTILS is unset")
except Exception as e:
    MEDRAG_AVAILABLE = False
    print(f"[WARNING] MedRAG not available: {e}")
    import traceback
    traceback.print_exc()


try:
    from sbu.agent.ikraph_loader import create_ikraph_loader, iKraphEntity
    IKRAPH_DATA_AVAILABLE = True
except ImportError:
    create_ikraph_loader = None
    IKRAPH_DATA_AVAILABLE = False
    print("[WARNING] iKraph data loader not found. Knowledge Graph RAG will be limited.")


if not IKRAPH_DATA_AVAILABLE:
    iKraphEntity = Any  # type: ignore


class RAGType(Enum):

    CHUNK_BASED = "chunk_based"
    KNOWLEDGE_GRAPH = "knowledge_graph"
    HYBRID = "hybrid"


@dataclass
class RAGResult:

    content: str
    source: str
    rag_type: RAGType
    score: float
    metadata: Dict[str, Any]
    entities: Optional[List[Dict]] = None
    relations: Optional[List[Dict]] = None
    title: Optional[str] = None


class IKraphRetriever:


    def __init__(self,
                 ikraph_full_dir: str = "./iKraph_full",
                 entity_limit: Optional[int] = None,
                 relation_limit: Optional[int] = None,
                 use_cache: bool = True):


        self.ikraph_full_dir = ikraph_full_dir
        self.enabled = IKRAPH_DATA_AVAILABLE

        if self.enabled:
            try:
                print(f"[iKraph-RAG] Loading iKraph knowledge graph...")
                self.loader = create_ikraph_loader(
                    data_dir=ikraph_full_dir,
                    use_cache=use_cache,
                    entity_limit=entity_limit,
                    relation_limit=relation_limit
                )
                print(f"[iKraph-RAG] iKraph data loaded successfully")
            except Exception as e:
                print(f"[iKraph-RAG] Failed to load iKraph data: {e}")
                self.loader = None
                self.enabled = False
        else:
            self.loader = None

    def search_entities(self, query: str, limit: int = 5) -> List[iKraphEntity]:


        if not self.enabled or not self.loader:
            return []


        entities = self.loader.search_entities_by_name(query, limit)


        if not entities:

            for entity_type in ['Chemical', 'Gene', 'Disease', 'Drug']:
                if entity_type.lower() in query.lower():
                    entities = self.loader.search_entities_by_type(entity_type, limit)
                    break

        return entities

    def search(self, query: str, top_k: int = 5) -> List[RAGResult]:


        if not self.enabled or not self.loader:
            return []

        results = []


        entities = self.search_entities(query, top_k * 2)

        for i, entity in enumerate(entities[:top_k]):

            relations = self.loader.get_entity_relations(entity.biokdeid)[:5]


            related_entities = self.loader.get_related_entities(entity.biokdeid, limit=3)


            content_parts = []


            content_parts.append(f"Entity: {entity.official_name}")
            content_parts.append(f"Type: {entity.entity_type}")
            if entity.subtype and entity.subtype != "NA":
                content_parts.append(f"Subtype: {entity.subtype}")
            if entity.common_name != entity.official_name:
                content_parts.append(f"Common name: {entity.common_name}")


            if relations:
                content_parts.append("\nRelations:")
                for rel in relations[:3]:
                    other_entity_id = rel.node_two_id if rel.node_one_id == entity.biokdeid else rel.node_one_id
                    other_entity = self.loader.entities.get(other_entity_id)
                    if other_entity:
                        content_parts.append(f"  - {rel.relation_type}: {other_entity.official_name}")


            if related_entities:
                content_parts.append("\nRelated entities:")
                for related_entity, relation in related_entities[:3]:
                    content_parts.append(f"  - {related_entity.official_name} ({relation.relation_type})")

            content = "\n".join(content_parts)


            score = 1.0 - (i / top_k)


            query_lower = query.lower()
            if query_lower in entity.official_name.lower():
                score += 0.5
            if query_lower in entity.common_name.lower():
                score += 0.3

            result = RAGResult(
                content=content,
                source=f"iKraph:{entity.biokdeid}",
                rag_type=RAGType.KNOWLEDGE_GRAPH,
                score=min(score, 1.0),
                metadata={
                    'entity_type': entity.entity_type,
                    'entity_id': entity.biokdeid,
                    'external_id': entity.external_id,
                    'species': entity.species
                },
                entities=[{
                    'id': entity.biokdeid,
                    'name': entity.official_name,
                    'type': entity.entity_type
                }],
                relations=[{
                    'type': rel.relation_type,
                    'source': rel.node_one_id,
                    'target': rel.node_two_id,
                    'score': rel.score
                } for rel in relations[:3]]
            )
            results.append(result)

        return results

    def get_statistics(self) -> Dict[str, Any]:

        if not self.enabled or not self.loader:
            return {'enabled': False}

        return {
            'enabled': True,
            'ikraph_stats': self.loader.get_statistics()
        }


class MedRAGChunkRetrieval:


    def __init__(
        self,
        retriever_name: str = "MedCPT",
        corpus_name: str = "Textbooks",
        db_dir: str = "./medrag_corpus",
        cache: bool = True,
        HNSW: bool = False
    ):


        self.retriever_name = retriever_name
        self.corpus_name = corpus_name
        self.db_dir = db_dir
        self.enabled = MEDRAG_AVAILABLE

        if self.enabled:
            try:
                self.retrieval_system = RetrievalSystem(
                    retriever_name=retriever_name,
                    corpus_name=corpus_name,
                    db_dir=db_dir,
                    cache=cache,
                    HNSW=HNSW
                )
                print(f"[MedRAG] Initialized with {retriever_name} on {corpus_name}")
            except Exception as e:
                print(f"[MedRAG] Initialization failed: {e}")
                self.enabled = False
                self.retrieval_system = None
        else:
            self.retrieval_system = None

    def search(self, query: str, top_k: int = 5) -> List[RAGResult]:


        if not self.enabled or not self.retrieval_system:
            return []

        try:

            texts, scores = self.retrieval_system.retrieve(query, k=top_k)

            results = []
            for i, (text, score) in enumerate(zip(texts, scores)):

                if isinstance(text, dict):
                    content = text.get('content', '')
                    title = text.get('title', '')
                    full_content = f"{title}: {content}" if title else content
                    source = text.get('source', f'medrag_{self.corpus_name}')
                else:
                    full_content = str(text)
                    title = ""
                    source = f'medrag_{self.corpus_name}'

                result = RAGResult(
                    content=full_content[:500],
                    source=source,
                    rag_type=RAGType.CHUNK_BASED,
                    score=float(score),
                    metadata={
                        'retriever': self.retriever_name,
                        'corpus': self.corpus_name,
                        'rank': i + 1
                    },
                    title=title
                )
                results.append(result)

            return results

        except Exception as e:
            print(f"[MedRAG] Search failed: {e}")
            return []


class IKraphEnhancedDualRAG:


    def __init__(
        self,
        memory_dir: str = str(OUTPUT / "ikraph_enhanced_dual_rag"),

        enable_ikraph: bool = True,
        ikraph_full_dir: str = "./iKraph_full",
        ikraph_entity_limit: Optional[int] = None,
        ikraph_relation_limit: Optional[int] = None,

        enable_medrag: bool = True,
        medrag_retriever: str = "MedCPT",
        medrag_corpus: str = "Textbooks",
        medrag_db_dir: str = "./medrag_corpus",
        medrag_cache: bool = True,
        medrag_HNSW: bool = False
    ):


        self.memory_dir = memory_dir
        os.makedirs(memory_dir, exist_ok=True)


        self.ikraph_rag = None
        if enable_ikraph:
            self.ikraph_rag = IKraphRetriever(
                ikraph_full_dir=ikraph_full_dir,
                entity_limit=ikraph_entity_limit,
                relation_limit=ikraph_relation_limit
            )
            if self.ikraph_rag.enabled:
                print("[Enhanced-DualRAG] iKraph RAG initialized")
            else:
                print("[Enhanced-DualRAG] iKraph RAG initialization failed")
                self.ikraph_rag = None


        self.medrag = None
        if enable_medrag:
            self.medrag = MedRAGChunkRetrieval(
                retriever_name=medrag_retriever,
                corpus_name=medrag_corpus,
                db_dir=medrag_db_dir,
                cache=medrag_cache,
                HNSW=medrag_HNSW
            )
            if self.medrag.enabled:
                print("[Enhanced-DualRAG] MedRAG Chunk Retrieval initialized")
            else:
                print("[Enhanced-DualRAG] MedRAG initialization failed")
                self.medrag = None


        self.config = {
            'ikraph_weight': 0.6,
            'medrag_weight': 0.4,
            'max_results': 10,
            'merge_strategy': 'weighted'
        }

    def search(
        self,
        query: str,
        search_type: RAGType = RAGType.HYBRID,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RAGResult]:


        results = []

        if search_type == RAGType.KNOWLEDGE_GRAPH:

            if self.ikraph_rag:
                results = self.ikraph_rag.search(query, top_k)
            else:
                print("[Enhanced-DualRAG] iKraph RAG not available")

        elif search_type == RAGType.CHUNK_BASED:

            if self.medrag:
                results = self.medrag.search(query, top_k)
            else:
                print("[Enhanced-DualRAG] MedRAG not available")

        elif search_type == RAGType.HYBRID:

            ikraph_results = []
            medrag_results = []


            if self.ikraph_rag:
                ikraph_results = self.ikraph_rag.search(query, top_k)


            if self.medrag:
                medrag_results = self.medrag.search(query, top_k)


            results = self._merge_results(ikraph_results, medrag_results, top_k)

        return results

    def _merge_results(
        self,
        ikraph_results: List[RAGResult],
        medrag_results: List[RAGResult],
        top_k: int
    ) -> List[RAGResult]:


        for result in ikraph_results:
            result.score *= self.config['ikraph_weight']

        for result in medrag_results:
            result.score *= self.config['medrag_weight']


        all_results = ikraph_results + medrag_results
        all_results.sort(key=lambda x: x.score, reverse=True)


        unique_results = []
        seen_content = set()

        for result in all_results:

            content_key = result.content[:100] if len(result.content) > 100 else result.content
            if content_key not in seen_content:
                unique_results.append(result)
                seen_content.add(content_key)

                if len(unique_results) >= top_k:
                    break

        return unique_results

    def get_statistics(self) -> Dict[str, Any]:

        stats = {
            'system': 'iKraph-Enhanced Dual RAG (iKraph + MedRAG)',
            'components': {}
        }

        if self.ikraph_rag:
            stats['components']['ikraph'] = self.ikraph_rag.get_statistics()
        else:
            stats['components']['ikraph'] = {'enabled': False}

        if self.medrag:
            stats['components']['medrag'] = {
                'enabled': self.medrag.enabled,
                'retriever': self.medrag.retriever_name,
                'corpus': self.medrag.corpus_name
            }
        else:
            stats['components']['medrag'] = {'enabled': False}

        stats['config'] = self.config

        return stats

    def export_knowledge(self, export_dir: str) -> Dict[str, str]:


        os.makedirs(export_dir, exist_ok=True)
        exported_files = {}


        stats_file = os.path.join(export_dir, 'ikraph_enhanced_dual_rag_stats.json')
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(self.get_statistics(), f, ensure_ascii=False, indent=2)
        exported_files['statistics'] = stats_file


        if self.ikraph_rag and self.ikraph_rag.enabled:
            ikraph_stats = self.ikraph_rag.get_statistics()
            ikraph_file = os.path.join(export_dir, 'ikraph_stats.json')
            with open(ikraph_file, 'w', encoding='utf-8') as f:
                json.dump(ikraph_stats, f, ensure_ascii=False, indent=2)
            exported_files['ikraph_stats'] = ikraph_file

        return exported_files


def create_ikraph_enhanced_dual_rag(
    memory_dir: str = str(OUTPUT / "ikraph_enhanced_dual_rag"),
    enable_ikraph: bool = True,
    enable_medrag: bool = True,
    medrag_retriever: str = "MedCPT",
    medrag_corpus: str = "Textbooks",
    ikraph_entity_limit: Optional[int] = None,
    ikraph_relation_limit: Optional[int] = None,
    ikraph_full_dir: str = "./iKraph_full",
    medrag_db_dir: str = "./medrag_corpus"
) -> IKraphEnhancedDualRAG:


    return IKraphEnhancedDualRAG(
        memory_dir=memory_dir,
        enable_ikraph=enable_ikraph,
        enable_medrag=enable_medrag,
        medrag_retriever=medrag_retriever,
        medrag_corpus=medrag_corpus,
        ikraph_entity_limit=ikraph_entity_limit,
        ikraph_relation_limit=ikraph_relation_limit,
        ikraph_full_dir=ikraph_full_dir,
        medrag_db_dir=medrag_db_dir
    )
