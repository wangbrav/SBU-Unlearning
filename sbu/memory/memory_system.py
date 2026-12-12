import os
import json
import hashlib
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple


from sbu.memory.memory_core import (
    Memory, MemoryType, DialogueTurn, Conversation, MemoryIndex
)
from sbu.memory.abstraction_engine import AbstractionEngine
from sbu.memory.knowledge_graph import KnowledgeGraph, Entity, Relation, Mention, to_rel_key
from sbu.memory.reflection_engine import ReflectionEngine


class MemorySystem:


    def __init__(self, storage_dir: str = "./memory_storage", readonly: bool = False):


        self.storage_dir = storage_dir
        self.readonly = readonly
        os.makedirs(storage_dir, exist_ok=True)


        self.memory_index = MemoryIndex()
        self.knowledge_graph = KnowledgeGraph(
            graph_path=os.path.join(storage_dir, "knowledge_graph.pkl"),
            readonly=readonly
        )
        self.abstraction_engine = AbstractionEngine()
        self.reflection_engine = ReflectionEngine()


        self.conversations: Dict[str, Conversation] = {}
        self.current_conversation: Optional[Conversation] = None


        self.memories: Dict[str, Memory] = {}


        self.external_knowledge = {}


        self.config = {
            'min_abstraction_conversations': 5,
            'max_memory_retrieval': 10,
            'reflection_threshold': 0.6,
            'enable_auto_abstraction': True,
            'enable_reflection': True,
            'enable_knowledge_graph': True
        }


        self._load_system_state()

    def start_conversation(self) -> str:

        session_id = hashlib.md5(
            datetime.now().isoformat().encode()
        ).hexdigest()[:16]

        self.current_conversation = Conversation(
            session_id=session_id,
            start_time=datetime.now()
        )
        self.conversations[session_id] = self.current_conversation


        self._create_memory(
            content=f"Started conversation session: {session_id}",
            memory_type=MemoryType.EPISODIC,
            metadata={'event': 'session_start', 'session_id': session_id}
        )

        return session_id

    def end_conversation(self) -> Dict[str, Any]:

        if not self.current_conversation:
            return {'error': 'No active conversation'}

        self.current_conversation.end_time = datetime.now()


        session_summary = self.abstraction_engine.abstract_conversation(
            self.current_conversation
        )

        if session_summary:
            self.current_conversation.summary = session_summary['content']
            self.current_conversation.topics = session_summary.get('topics', [])


            self._create_memory(
                content=session_summary['content'],
                memory_type=MemoryType.EPISODIC,
                metadata={
                    'session_id': self.current_conversation.session_id,
                    'summary_data': session_summary
                },
                importance=0.6,
                abstraction_level=2
            )


        if self.config['enable_auto_abstraction'] and not self.readonly:
            self._check_and_perform_abstraction()


        if not self.readonly:
            self._save_system_state()
        else:
            print(f"[MemorySystem] Skipping save in readonly mode (end_conversation)")

        result = {
            'session_id': self.current_conversation.session_id,
            'duration': (self.current_conversation.end_time - self.current_conversation.start_time).total_seconds(),
            'turns': len(self.current_conversation.turns),
            'summary': self.current_conversation.summary
        }

        self.current_conversation = None
        return result

    def add_dialogue_turn(self,
                         query: str,
                         response: str,
                         correctness_score: float = 1.0,
                         metadata: Dict = None) -> Dict[str, Any]:


        if not self.current_conversation:
            self.start_conversation()


        turn = DialogueTurn(
            query=query,
            response=response,
            timestamp=datetime.now(),
            metadata=metadata or {},
            correctness_score=correctness_score
        )

        self.current_conversation.add_turn(query, response, metadata)


        turn_memory = self._create_memory(
            content=f"Q: {query}\nA: {response}",
            memory_type=MemoryType.EPISODIC,
            metadata={
                'session_id': self.current_conversation.session_id,
                'turn_index': len(self.current_conversation.turns),
                'query': query,
                'response': response,
                'correctness_score': correctness_score
            },
            importance=0.5 * correctness_score
        )


        if self.config['enable_knowledge_graph']:
            self._update_knowledge_graph(turn, turn_memory_id=turn_memory.id)


        if self.config['enable_reflection'] and correctness_score < self.config['reflection_threshold']:
            reflection = self.reflection_engine.generate_reflection(
                turn=turn,
                context=self.current_conversation
            )


            reflection_memory = self._create_memory(
                content=reflection.insight,
                memory_type=MemoryType.REFLECTION,
                metadata={
                    'reflection_id': reflection.id,
                    'reflection_type': reflection.reflection_type.value,
                    'action_plan': reflection.action_plan
                },
                importance=0.8
            )


            if hasattr(self, 'chain_tracker'):
                self.chain_tracker.add_derived_relation(
                    source_id=turn_memory.id,
                    derived_id=reflection_memory.id,
                    derived_type='reflection',
                    metadata={'reflection_id': reflection.id}
                )

        return {
            'turn_id': turn_memory.id,
            'session_id': self.current_conversation.session_id,
            'turn_index': len(self.current_conversation.turns)
        }

    def search_memories(self,
                       query: str,
                       top_k: int = 5,
                       memory_types: List[MemoryType] = None,
                       min_importance: float = 0.0) -> List[Memory]:


        import re


        stopwords = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'boy', 'did', 'she', 'use', 'her', 'how', 'its', 'the', 'this', 'that', 'with', 'from', 'they', 'been', 'have', 'were', 'said', 'each', 'which', 'their', 'time', 'will', 'about', 'would', 'there', 'could', 'other'}


        keywords = [
            token.lower() for token in re.findall(r'\b[a-zA-Z]{2,}\b', query)
            if token.lower() not in stopwords
        ]


        if not keywords:
            keywords = [word.lower() for word in query.split() if len(word) >= 2 and word.lower() not in stopwords]


        memory_ids = set()
        for keyword in keywords[:10]:
            keyword_results = self.memory_index.search_by_keyword(keyword)
            memory_ids.update(keyword_results)

        memory_ids = list(memory_ids)


        if memory_types:
            type_filtered_ids = []
            for mem_type in memory_types:
                type_filtered_ids.extend(
                    self.memory_index.search_by_type(mem_type)
                )
            memory_ids = list(set(memory_ids) & set(type_filtered_ids))


        if min_importance > 0:
            importance_filtered_ids = self.memory_index.search_by_importance(
                min_importance
            )
            memory_ids = list(set(memory_ids) & set(importance_filtered_ids))


        memories = []
        for memory_id in memory_ids:
            memory = self.memory_index.get_memory(memory_id)
            if memory:
                memories.append(memory)


        if self.config['enable_knowledge_graph'] and len(memories) < top_k:
            kg_memories = self._search_via_knowledge_graph(query, top_k - len(memories))
            memories.extend(kg_memories)


        memories.sort(key=lambda m: (m.importance_score, m.access_count), reverse=True)
        return memories[:top_k]

    def get_reflection_insights(self) -> Dict[str, Any]:

        return self.reflection_engine.get_reflection_summary()

    def apply_reflection_improvements(self) -> Dict[str, Any]:


        unapplied_reflections = [
            ref for ref in self.reflection_engine.reflection_history
            if not ref.applied
        ]

        improvements = []
        for reflection in unapplied_reflections[:3]:
            result = self.reflection_engine.apply_reflection(reflection.id)
            if result['success']:
                improvements.append(result['improvements'])


        new_rules = self.reflection_engine.extract_rules(min_frequency=2)

        return {
            'applied_reflections': len(improvements),
            'improvements': improvements,
            'new_rules': len(new_rules),
            'active_rules': len(self.reflection_engine.get_active_rules())
        }

    def get_knowledge_graph_stats(self) -> Dict[str, Any]:

        return self.knowledge_graph.get_statistics()

    def export_knowledge_graph(self, path: str = None) -> Dict:

        if not path:
            path = os.path.join(self.storage_dir, "knowledge_graph.json")
        return self.knowledge_graph.export_to_json(path)

    def add_external_knowledge(self, source: str, content: str, metadata: Dict = None) -> str:


        knowledge_id = hashlib.md5(
            f"{source}_{content[:100]}_{datetime.now().isoformat()}".encode()
        ).hexdigest()[:16]


        memory = self._create_memory(
            content=content,
            memory_type=MemoryType.EXTERNAL,
            metadata={
                'source': source,
                'added_at': datetime.now().isoformat(),
                **(metadata or {})
            },
            importance=0.7
        )

        self.external_knowledge[knowledge_id] = {
            'memory_id': memory.id,
            'source': source,
            'content': content,
            'metadata': metadata
        }

        return knowledge_id

    def _create_memory(self,
                      content: str,
                      memory_type: MemoryType,
                      metadata: Dict = None,
                      importance: float = 0.5,
                      abstraction_level: int = 0) -> Memory:

        memory_id = hashlib.md5(
            f"{content[:50]}_{datetime.now().isoformat()}".encode()
        ).hexdigest()[:16]

        memory = Memory(
            id=memory_id,
            content=content,
            memory_type=memory_type,
            timestamp=datetime.now(),
            metadata=metadata or {},
            importance_score=importance,
            abstraction_level=abstraction_level
        )


        self.memories[memory_id] = memory
        self.memory_index.add_to_index(memory)

        return memory

    def _update_knowledge_graph(self, turn: DialogueTurn, turn_memory_id: str = None):


        query_entities = self._extract_entities(turn.query)
        response_entities = self._extract_entities(turn.response)


        created_entity_ids = []
        created_relation_ids = []


        for entity_text, entity_type in query_entities:
            concept_id = f"{entity_type}_{entity_text}"


            if concept_id not in self.knowledge_graph.entity_index:
                entity = Entity(
                    id=concept_id,
                    name=entity_text,
                    entity_type=entity_type,
                    properties={'layer': 'concept'}
                )
                self.knowledge_graph.add_entity(entity)


            mention_id = "mention_" + hashlib.md5(
                f"{self.current_conversation.session_id}_{concept_id}_query_{datetime.now().isoformat()}".encode()
            ).hexdigest()[:16]
            mention = Mention(
                id=mention_id,
                concept_id=concept_id,
                session_id=self.current_conversation.session_id,
                turn_id=turn_memory_id,
                source='query',
                context=turn.query[:200],
                confidence=1.0
            )
            self.knowledge_graph.add_mention(mention)
            created_entity_ids.append(concept_id)

        for entity_text, entity_type in response_entities:
            concept_id = f"{entity_type}_{entity_text}"


            if concept_id not in self.knowledge_graph.entity_index:
                entity = Entity(
                    id=concept_id,
                    name=entity_text,
                    entity_type=entity_type,
                    properties={'layer': 'concept'}
                )
                self.knowledge_graph.add_entity(entity)


            mention_id = "mention_" + hashlib.md5(
                f"{self.current_conversation.session_id}_{concept_id}_response_{datetime.now().isoformat()}".encode()
            ).hexdigest()[:16]
            mention = Mention(
                id=mention_id,
                concept_id=concept_id,
                session_id=self.current_conversation.session_id,
                turn_id=turn_memory_id,
                source='response',
                context=turn.response[:200],
                confidence=1.0
            )
            self.knowledge_graph.add_mention(mention)
            created_entity_ids.append(concept_id)


        if query_entities and response_entities:
            for q_entity, q_type in query_entities[:2]:
                for r_entity, r_type in response_entities[:2]:
                    relation = Relation(
                        source_id=f"{q_type}_{q_entity}",
                        target_id=f"{r_type}_{r_entity}",
                        relation_type="dialogue_relation"
                    )
                    try:
                        self.knowledge_graph.add_relation(relation)

                        relation_id = relation.properties.get('id') or to_rel_key(
                            relation.source_id, relation.relation_type, relation.target_id
                        )
                        created_relation_ids.append(relation_id)
                    except ValueError:

                        pass

        # De-duplicate entity and relation IDs to avoid double-counting
        created_entity_ids = list(set(created_entity_ids))
        created_relation_ids = list(set(created_relation_ids))


        if turn_memory_id and (created_entity_ids or created_relation_ids):

            if hasattr(self, 'chain_tracker'):
                for entity_id in created_entity_ids:
                    self.chain_tracker.add_derived_relation(
                        source_id=turn_memory_id,
                        derived_id=entity_id,
                        derived_type='kg_entity'
                    )
                for relation_id in created_relation_ids:
                    self.chain_tracker.add_derived_relation(
                        source_id=turn_memory_id,
                        derived_id=relation_id,
                        derived_type='kg_relation'
                    )


            if hasattr(self, 'kg_ref_counter'):
                self.kg_ref_counter.add_references(
                    entity_ids=created_entity_ids,
                    relation_ids=created_relation_ids
                )

    def _extract_entities(self, text: str) -> List[Tuple[str, str]]:

        entities = []


        question_words = ['what', 'who', 'when', 'where', 'why', 'how']
        for word in question_words:
            if word in text.lower():
                entities.append((word, 'question'))


        words = text.split()
        for word in words:
            if len(word) > 5 and word.isalpha():
                entities.append((word.lower(), 'concept'))

        return entities[:3]

    def _search_via_knowledge_graph(self, query: str, limit: int) -> List[Memory]:

        memories = []


        entities = self._extract_entities(query)

        for entity_text, entity_type in entities:
            entity_id = f"{entity_type}_{entity_text}"


            related = self.knowledge_graph.find_related_entities(entity_id, max_distance=2)


            if hasattr(self, 'kg_ref_counter'):
                filtered_related = []
                for related_id, distance in related:
                    ref_count = self.kg_ref_counter.get_refcount(entity_id=related_id)
                    if ref_count > 0:
                        filtered_related.append((related_id, distance))
                related = filtered_related

            for related_id, distance in related[:limit]:

                related_memories = self.memory_index.search_by_keyword(related_id.split('_')[1])
                for mem_id in related_memories[:2]:
                    memory = self.memory_index.get_memory(mem_id)
                    if memory and memory not in memories:
                        memories.append(memory)

        return memories[:limit]

    def _check_and_perform_abstraction(self):

        recent_conversations = list(self.conversations.values())[-self.config['min_abstraction_conversations']:]

        if len(recent_conversations) >= self.config['min_abstraction_conversations']:

            abstractions = self.abstraction_engine.abstract_multiple_conversations(
                recent_conversations
            )


            for abstraction in abstractions:
                memory = self.abstraction_engine.create_abstracted_memory(abstraction)
                self.memories[memory.id] = memory
                self.memory_index.add_to_index(memory)

    def save_checkpoint(self):


        try:
            self._save_system_state_atomic()
            print(f"[MemorySystem] Checkpoint saved: {len(self.memories)} memories")
        except Exception as e:
            print(f"[MemorySystem] Failed to save checkpoint: {e}")


    def _save_system_state(self):

        self._save_system_state_atomic()

    def _save_system_state_atomic(self):


        if self.readonly:
            print(f"[MemorySystem] Skipping save in readonly mode")
            return


        memories_path = os.path.join(self.storage_dir, "memories.json")
        memories_tmp = memories_path + ".tmp"
        memories_data = {
            mem_id: mem.to_dict()
            for mem_id, mem in self.memories.items()
        }
        with open(memories_tmp, 'w', encoding='utf-8') as f:
            json.dump(memories_data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(memories_tmp, memories_path)


        conversations_path = os.path.join(self.storage_dir, "conversations.json")
        conversations_tmp = conversations_path + ".tmp"
        conversations_data = {
            conv_id: conv.to_dict()
            for conv_id, conv in self.conversations.items()
        }
        with open(conversations_tmp, 'w', encoding='utf-8') as f:
            json.dump(conversations_data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(conversations_tmp, conversations_path)


        self.knowledge_graph.save_graph()


        reflections_path = os.path.join(self.storage_dir, "reflections.json")
        reflections_tmp = reflections_path + ".tmp"

        self.reflection_engine.export_reflections(reflections_tmp)

        if os.path.exists(reflections_tmp):
            os.replace(reflections_tmp, reflections_path)

    def _load_system_state(self):


        memories_path = os.path.join(self.storage_dir, "memories.json")
        if os.path.exists(memories_path):
            with open(memories_path, 'r', encoding='utf-8') as f:
                memories_data = json.load(f)
                for mem_id, mem_data in memories_data.items():
                    memory = Memory.from_dict(mem_data)
                    self.memories[mem_id] = memory
                    self.memory_index.add_to_index(memory)


        conversations_path = os.path.join(self.storage_dir, "conversations.json")
        if os.path.exists(conversations_path):
            with open(conversations_path, 'r', encoding='utf-8') as f:
                conversations_data = json.load(f)
                for conv_id, conv_data in conversations_data.items():

                    conv = Conversation(
                        session_id=conv_id,
                        start_time=datetime.fromisoformat(conv_data['start_time']),
                        end_time=datetime.fromisoformat(conv_data['end_time']) if conv_data.get('end_time') else None,
                        summary=conv_data.get('summary'),
                        topics=conv_data.get('topics', []),
                        entities=conv_data.get('entities', [])
                    )
                    self.conversations[conv_id] = conv

    def get_system_stats(self) -> Dict[str, Any]:

        return {
            'total_memories': len(self.memories),
            'memory_types': {
                mem_type.value: len(self.memory_index.search_by_type(mem_type))
                for mem_type in MemoryType
            },
            'total_conversations': len(self.conversations),
            'active_conversation': self.current_conversation.session_id if self.current_conversation else None,
            'knowledge_graph': self.knowledge_graph.get_statistics(),
            'reflection_insights': self.reflection_engine.metrics,
            'external_knowledge_count': len(self.external_knowledge)
        }

    def get_all_memories(self) -> Dict[str, Memory]:


        return self.memories.copy()

    def delete_memory(self, memory_id: str) -> bool:


        if memory_id not in self.memories:
            return False


        del self.memories[memory_id]


        self.memory_index.remove_from_index(memory_id)


        self._save_system_state()

        return True

    def delete_memories(self, memory_ids: List[str]) -> int:


        deleted_count = 0

        for mem_id in memory_ids:
            if mem_id in self.memories:
                del self.memories[mem_id]
                deleted_count += 1


        if deleted_count > 0:
            self._rebuild_memory_index()
            self._save_system_state()

        return deleted_count

    def _rebuild_memory_index(self):


        self.memory_index = MemoryIndex()


        for memory_id, memory in self.memories.items():
            self.memory_index.add_to_index(memory)
