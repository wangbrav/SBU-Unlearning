import os
import traceback
from datetime import datetime
import json

from tqdm import tqdm

from sbu.agent.qa import Agent as BaseAgent
from sbu.memory.memory_system import MemorySystem
from sbu.memory.rag_external_knowledge import RAGExternalKnowledge
from sbu.memory.memory_core import DialogueTurn, MemoryType
from sbu.paths import OUTPUT


try:
    from sbu.memory.medical_knowledge_coordinator import create_medical_knowledge_coordinator
    from sbu.memory.unified_reflection_system import create_unified_reflection_system
    MEDICAL_SYSTEMS_AVAILABLE = True
except ImportError:
    MEDICAL_SYSTEMS_AVAILABLE = False
    print("[WARNING] Medical knowledge systems unavailable")


try:
    from sbu.agent.ikraph_enhanced_dual_rag import RAGType, create_ikraph_enhanced_dual_rag
    IKRAPH_DUAL_RAG_AVAILABLE = True
except Exception:
    IKRAPH_DUAL_RAG_AVAILABLE = False
    print("[WARNING] iKraph and MedRAG retrieval unavailable")

try:
    from sbu.memory.hybrid_memory_search import HybridMemorySearch
    HYBRID_MEMORY_SEARCH_AVAILABLE = True
except Exception:
    HYBRID_MEMORY_SEARCH_AVAILABLE = False
    print("[WARNING] Hybrid memory search unavailable")


class MemoryEnhancedAgent(BaseAgent):


    def __init__(self,
                 instruction,
                 role,
                 examples=None,
                 model_info='gpt-4o-mini',
                 memory_dir=str(OUTPUT / "memory"),
                 enable_memory=True,
                 enable_rag=True,
                 enable_dual_rag=False,
                 enable_ikraph=True,
                 enable_medrag=True,
                 enable_medical_systems=True,
                 enable_medical_reflection=True,
                 enable_general_reflection=True,
                 enable_hybrid_memory_search=True,
                 hybrid_search_semantic_weight=0.7,
                 readonly=False,
                 ):


        super().__init__(instruction, role, examples, model_info)

        self.enable_memory = enable_memory
        self.enable_rag = enable_rag
        self.enable_dual_rag = enable_dual_rag and IKRAPH_DUAL_RAG_AVAILABLE
        self.enable_medical_systems = enable_medical_systems and MEDICAL_SYSTEMS_AVAILABLE
        self.enable_medical_reflection = enable_medical_reflection
        self.enable_general_reflection = enable_general_reflection
        self.readonly = readonly

        if readonly:
            print("[Agent] Read-only mode enabled")


        self.enable_hybrid_memory_search = enable_hybrid_memory_search and HYBRID_MEMORY_SEARCH_AVAILABLE
        self.hybrid_search_semantic_weight = hybrid_search_semantic_weight

        if self.enable_memory:

            self.memory_system = MemorySystem(storage_dir=memory_dir, readonly=readonly)


            try:
                from sbu.memory.unlearning.derived_chain_tracker import DerivedChainTracker
                from sbu.memory.unlearning.kg_ref_counter import KGRefCounter

                self.memory_system.chain_tracker = DerivedChainTracker(base_dir=memory_dir)
                self.memory_system.kg_ref_counter = KGRefCounter(base_dir=memory_dir)
                print("[Agent] Unlearning components initialized")
            except ImportError as e:
                print(f"[Agent] Warning: Unlearning components not available: {e}")


            if self.enable_hybrid_memory_search:
                self.hybrid_memory_search = None
                hybrid_search_dir = f"{memory_dir}/hybrid_search"

                try:

                    self.hybrid_memory_search = HybridMemorySearch(
                        memory_dir=hybrid_search_dir,
                        embedding_model=self._get_embedding_model_name(),
                        enable_semantic=True,
                        api_client=self._get_openai_client()
                    )
                    print(f"[Agent] Hybrid memory search enabled with semantic weight: {self.hybrid_search_semantic_weight}")


                    if not hasattr(self.hybrid_memory_search, 'search') or not hasattr(self.hybrid_memory_search, 'add_memory'):
                        raise AttributeError("HybridMemorySearch missing essential methods")

                except ImportError as e:
                    print(f"[Agent] Hybrid memory search disabled: missing dependencies ({e})")
                    self.hybrid_memory_search = None
                    self.enable_hybrid_memory_search = False

                except Exception as e:
                    print(f"[Agent] Hybrid memory search initialization failed: {e}")
                    print(f"[Agent] Falling back to traditional memory search only")
                    self.hybrid_memory_search = None
                    self.enable_hybrid_memory_search = False


                if self.hybrid_memory_search and self.enable_hybrid_memory_search:
                    try:


                        sync_marker_file = os.path.join(memory_dir, ".hybrid_sync_completed")

                        if os.path.exists(sync_marker_file):

                            print("[Agent] Hybrid search already synced, skipping initial sync")
                            self._hybrid_sync_needed = False
                        else:

                            print("[Agent] Scheduling initial memory sync to hybrid search...")

                            self._hybrid_sync_needed = True
                    except Exception as e:
                        print(f"[Agent] Initial sync scheduling failed: {e}")

            else:
                self.hybrid_memory_search = None
                if enable_hybrid_memory_search:
                    print("[Agent] Hybrid memory search requested but disabled by configuration")


            if self.enable_dual_rag:

                dual_rag_dir = f"{memory_dir}/ikraph_dual_rag"

                _ikraph_dir = os.environ.get("IKRAPH_DIR", "data/ikraph")
                _medrag_dir = os.environ.get("MEDRAG_CORPUS", "data/medrag")
                self.dual_rag = create_ikraph_enhanced_dual_rag(
                    memory_dir=dual_rag_dir,
                    enable_ikraph=enable_ikraph,
                    enable_medrag=enable_medrag,
                    ikraph_full_dir=os.path.abspath(_ikraph_dir),
                    medrag_retriever="BM25",
                    medrag_corpus="Textbooks",
                    medrag_db_dir=os.path.abspath(_medrag_dir)
                )
                self.rag = None


                components = []
                if enable_ikraph:
                    components.append("iKraph")
                if enable_medrag:
                    components.append("MedRAG")
                components_str = " + ".join(components) if components else "None"
                print(f"[Agent] Using Dual RAG system with: {components_str}")
            elif self.enable_rag:

                self.rag = RAGExternalKnowledge(storage_dir=f"{memory_dir}/rag_kb")
                self.dual_rag = None
                print(f"[Agent] Using Single RAG system")
            else:
                self.rag = None
                self.dual_rag = None


            if self.enable_medical_systems:
                try:

                    self.medical_coordinator = create_medical_knowledge_coordinator(
                        model_name="gpt-4o-mini",
                        storage_dir=f"{memory_dir}/medical_knowledge",
                        enable_reflection=self.enable_medical_reflection
                    )
                    print(f"[Agent] Medical knowledge coordinator initialized")
                except Exception as e:
                    print(f"[Agent] Medical coordinator failed: {e}")
                    self.medical_coordinator = None
            else:
                self.medical_coordinator = None


            if self.enable_medical_reflection or self.enable_general_reflection:
                try:
                    self.unified_reflection = create_unified_reflection_system(
                        storage_dir=f"{memory_dir}/unified_reflection",
                        enable_medical=self.enable_medical_reflection,
                        enable_general=self.enable_general_reflection
                    )
                    print(f"[Agent] Unified reflection system initialized")
                except Exception as e:
                    print(f"[Agent] Unified reflection failed: {e}")
                    self.unified_reflection = None
            else:
                self.unified_reflection = None


            self.current_session = None


            self.memory_usage_stats = {
                'queries_processed': 0,
                'memories_retrieved': 0,
                'reflections_generated': 0,
                'medical_reflections_triggered': 0,
                'general_reflections_triggered': 0,
                'dual_rag_kg_queries': 0,
                'dual_rag_chunk_queries': 0,
            }

    def start_session(self):

        if self.enable_memory:
            session_id = self.memory_system.start_conversation()
            self.current_session = session_id
            return session_id
        return None

    def end_session(self):

        if self.enable_memory and self.current_session:
            summary = self.memory_system.end_conversation()
            self.current_session = None
            return summary
        return None

    def chat_with_memory(self,
                        message: str,
                        use_memory=True,
                        use_rag=True,
                        use_dual_rag=None,
                        dual_rag_type=None,
                        correctness_score=1.0,
                        correct_answer=None,
                        medical_entities=None) -> str:


        if self.enable_memory and not self.current_session:
            self.start_session()


        is_medical_query = self._is_medical_query(message, medical_entities)


        if is_medical_query and self.enable_medical_systems and self.medical_coordinator and not self.readonly:
            try:

                qa_case = {
                    'question': message,
                    'medical_entities': medical_entities or [],
                    'correct_answer': correct_answer
                }

                self.medical_coordinator.process_medical_qa(
                    qa_case=qa_case,
                    correctness_score=correctness_score
                )
            except Exception as e:
                print(f"[Medical Coordinator] Failed: {e}")


        retrieved_context = ""
        if self.enable_memory and use_memory:
            relevant_memories = []


            if self.enable_hybrid_memory_search and self.hybrid_memory_search:
                try:

                    if hasattr(self, '_hybrid_sync_needed') and self._hybrid_sync_needed:
                        print("[Agent] Performing initial sync to hybrid search...")
                        sync_success = self.sync_memories_to_hybrid_search()


                        self._hybrid_sync_needed = False

                        if sync_success:
                            print("[Agent] Initial sync completed successfully")
                        else:
                            print("[Agent] Initial sync completed with some failures, but continuing (will not retry)")


                        try:
                            sync_marker_file = os.path.join(self.memory_system.storage_dir, ".hybrid_sync_completed")
                            with open(sync_marker_file, 'w') as f:
                                f.write("sync_completed")
                            print(f"[Agent] Created sync marker file: {sync_marker_file}")
                        except Exception as e:
                            print(f"[Agent] Warning: Failed to create sync marker file: {e}")


                    if not hasattr(self.hybrid_memory_search, 'search'):
                        raise AttributeError("Hybrid search system not properly initialized")


                    memory_contents = {}
                    all_memories = self.memory_system.search_memories(
                        query=message,
                        top_k=5,
                        memory_types=[MemoryType.EPISODIC, MemoryType.SEMANTIC, MemoryType.EXTERNAL]
                    )


                    for memory in all_memories:
                        memory_contents[memory.id] = memory.content


                    hybrid_results = self.search_memories_hybrid(
                        query=message,
                        memory_contents=memory_contents,
                        top_k=2
                    )


                    for memory_id, score in hybrid_results:
                        for memory in all_memories:
                            if memory.id == memory_id:
                                relevant_memories.append(memory)
                                break

                    print(f"[Agent] Hybrid search found {len(relevant_memories)} relevant memories")

                except Exception as e:
                    print(f"[Agent] Hybrid search failed, falling back to traditional search: {e}")

                    self.enable_hybrid_memory_search = False

                    relevant_memories = self.memory_system.search_memories(
                        query=message,
                        top_k=3,
                        memory_types=[MemoryType.EPISODIC, MemoryType.SEMANTIC, MemoryType.EXTERNAL]
                    )
            else:

                relevant_memories = self.memory_system.search_memories(
                    query=message,
                    top_k=2,
                    memory_types=[MemoryType.EPISODIC, MemoryType.SEMANTIC, MemoryType.EXTERNAL]
                )

            if relevant_memories:
                retrieved_context = "\n[Relevant Past Memories]:\n"
                for i, memory in enumerate(relevant_memories, 1):
                    retrieved_context += f"{i}. {memory.content[:200]}...\n"

                self.memory_usage_stats['memories_retrieved'] += len(relevant_memories)


        external_knowledge = ""


        if use_dual_rag is None:
            use_dual_rag = self.enable_dual_rag

        if use_dual_rag and self.dual_rag and use_rag:

            if dual_rag_type is None:
                dual_rag_type = RAGType.HYBRID

            dual_results = self.dual_rag.search(
                query=message,
                search_type=dual_rag_type,
                top_k=2
            )

            if dual_results:
                external_knowledge = "\n[External Knowledge (iKGraph Enhanced Dual RAG)]:\n"
                for i, result in enumerate(dual_results, 1):
                    source_type = f"[{result.rag_type.value}]"
                    external_knowledge += f"{i}. {source_type} {result.content[:500]}\n"


                for result in dual_results:
                    if result.rag_type == RAGType.KNOWLEDGE_GRAPH:
                        self.memory_usage_stats['dual_rag_kg_queries'] += 1
                    elif result.rag_type == RAGType.CHUNK_BASED:
                        self.memory_usage_stats['dual_rag_chunk_queries'] += 1

        elif self.enable_rag and use_rag and self.rag:

            rag_results = self.rag.retrieve(message, top_k=1)

            if rag_results:
                external_knowledge = "\n[External Knowledge]:\n"
                for i, result in enumerate(rag_results, 1):
                    external_knowledge += f"{i}. {result['content'][:200]}...\n"


        enhanced_message = message


        if retrieved_context:
            enhanced_message = retrieved_context + "\n" + enhanced_message

        if external_knowledge:
            enhanced_message = external_knowledge + "\n" + enhanced_message


        self._truncate_message_history(max_history_turns=3)


        response = super().chat(enhanced_message)


        if self.enable_memory and not self.readonly:
            memory_result = self.memory_system.add_dialogue_turn(
                query=message,
                response=response,
                correctness_score=correctness_score,
                metadata={
                    'role': self.role,
                    'used_memory': use_memory,
                    'used_rag': use_rag,
                    'retrieved_memory_count': len(relevant_memories) if use_memory else 0,
                    'medical_context_used': False,
                    'is_medical_query': is_medical_query
                }
            )


            if self.enable_hybrid_memory_search and self.hybrid_memory_search and memory_result:
                try:

                    dialogue_content = f"Query: {message}\nResponse: {response}"
                    dialogue_memory_id = f"dialogue_{memory_result.get('dialogue_id', 'unknown')}"

                    hybrid_result = self.add_memory_to_hybrid_search(
                        memory_id=dialogue_memory_id,
                        content=dialogue_content,
                        force_add=False
                    )


                    if hybrid_result:
                        if hybrid_result.get('success'):
                            print(f"[Agent] Added dialogue to hybrid search: {dialogue_memory_id}")
                            if hybrid_result.get('replay_completed'):
                                print(f"[Agent] Memory replay was triggered and completed")
                        else:
                            print(f"[Agent] Failed to add dialogue to hybrid search: {hybrid_result.get('reason', 'unknown')}")

                except Exception as e:
                    print(f"[Agent] Failed to add dialogue to hybrid search: {e}")

            self.memory_usage_stats['queries_processed'] += 1


            if not self.readonly and (correctness_score < 0.7 or (correct_answer and is_medical_query)):
                try:

                    if self.unified_reflection:

                        turn = DialogueTurn(
                            query=message,
                            response=response,
                            timestamp=datetime.now(),
                            correctness_score=correctness_score
                        )

                        reflection_result = self.unified_reflection.trigger_reflection(
                            turn=turn,
                            domain="medical" if is_medical_query else "general",
                            feedback=f"Correctness score: {correctness_score}",
                            reasoning_chain=None,
                            predicted_answer=response if is_medical_query else None,
                            correct_answer=correct_answer if is_medical_query else None,
                            medical_entities=medical_entities
                        )

                        if reflection_result['medical_reflection']:
                            self.memory_usage_stats['medical_reflections_triggered'] += 1
                        if reflection_result['general_reflection']:
                            self.memory_usage_stats['general_reflections_triggered'] += 1

                        self.memory_usage_stats['reflections_generated'] += 1

                        print(f"[Unified Reflection] Triggered for {'medical' if is_medical_query else 'general'} domain")

                except Exception as e:
                    print(f"[Reflection] Failed: {e}")

        return response

    def _truncate_message_history(self, max_history_turns: int = 3):


        if not hasattr(self, 'messages') or len(self.messages) <= 1:
            return


        few_shot_end_idx = 1

        for i in range(1, len(self.messages)):
            msg = self.messages[i]

            if msg.get('role') == 'assistant' and 'Answer:' in msg.get('content', ''):
                few_shot_end_idx = i + 1
            else:

                break


        total_messages = len(self.messages)


        recent_messages_count = max_history_turns * 2


        if total_messages <= few_shot_end_idx + recent_messages_count:
            return


        recent_start_idx = total_messages - recent_messages_count


        if recent_start_idx > few_shot_end_idx:
            removed_count = recent_start_idx - few_shot_end_idx
            self.messages = self.messages[:few_shot_end_idx] + self.messages[recent_start_idx:]
            print(f"[Agent] Truncated {removed_count} old messages, kept {len(self.messages)} messages (system + examples + last {max_history_turns} turns)")

    def _is_medical_query(self, query: str, medical_entities: list = None) -> bool:


        if medical_entities and len(medical_entities) > 0:
            return True


        medical_keywords = [
            'patient', 'diagnosis', 'treatment', 'medication', 'drug', 'disease',
            'symptom', 'therapy', 'clinical', 'medical', 'antibiotic', 'pregnancy',
            'fever', 'pain', 'infection', 'doctor', 'hospital', 'surgery',
            'blood', 'heart', 'lung', 'brain', 'cancer', 'diabetes', 'pregnant',
            'uti', 'urination', 'prescription', 'contraindicated', 'syndrome'
        ]

        query_lower = query.lower()
        return any(keyword in query_lower for keyword in medical_keywords)

    def get_recent_memories(self, limit=10):


        if hasattr(self, '_recent_memories'):
            return self._recent_memories[-limit:] if self._recent_memories else []
        return []

    def add_to_personal_memory(self, content, source, metadata=None):


        if self.readonly:
            return None

        if not self.enable_memory:
            print(f"[Warning] Memory system is disabled. Cannot add to personal memory.")
            return None


        memory_entry = {
            'type': 'knowledge_injection',
            'content': content,
            'source': source,
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata or {}
        }


        if not hasattr(self, '_recent_memories'):
            self._recent_memories = []
        self._recent_memories.append(memory_entry)


        if len(self._recent_memories) > 50:
            self._recent_memories = self._recent_memories[-50:]


        memory_id = self.memory_system.add_external_knowledge(
            source=source,
            content=content,
            metadata=metadata or {}
        )

        print(f"[Memory] Added knowledge to personal memory: {source}")
        return memory_id

    def get_memory_stats(self):

        stats = {
            'usage': self.memory_usage_stats,
        }

        if self.enable_memory:
            stats['memory_system'] = self.memory_system.get_system_stats()

        if self.enable_dual_rag and self.dual_rag:
            stats['dual_rag'] = self.dual_rag.get_statistics()
            stats['dual_rag']['kg_queries'] = self.memory_usage_stats['dual_rag_kg_queries']
            stats['dual_rag']['chunk_queries'] = self.memory_usage_stats['dual_rag_chunk_queries']
        elif self.enable_rag and self.rag:
            stats['rag'] = self.rag.get_statistics()


        if self.enable_medical_systems and self.medical_coordinator:
            try:
                stats['medical_coordinator'] = self.medical_coordinator.get_system_overview()
            except Exception as e:
                print(f"[Stats] Medical coordinator stats failed: {e}")


        if self.unified_reflection:
            try:
                stats['unified_reflection'] = self.unified_reflection.get_system_statistics()
            except Exception as e:
                print(f"[Stats] Unified reflection stats failed: {e}")

        return stats

    def apply_learned_improvements(self):

        if self.enable_memory:
            improvements = self.memory_system.apply_reflection_improvements()
            return improvements
        return None

    def export_memory_knowledge(self, export_dir: str = str(OUTPUT / "memory_export")):

        os.makedirs(export_dir, exist_ok=True)

        results = {}

        if self.enable_memory:

            stats = self.memory_system.get_system_stats()
            with open(f"{export_dir}/memory_stats.json", 'w', encoding='utf-8') as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
            results['memory_stats'] = f"{export_dir}/memory_stats.json"


            self.memory_system.export_knowledge_graph(
                f"{export_dir}/knowledge_graph.json"
            )
            results['knowledge_graph'] = f"{export_dir}/knowledge_graph.json"

        if self.enable_dual_rag and self.dual_rag:

            dual_rag_export = self.dual_rag.export_knowledge(export_dir)
            results['dual_rag'] = dual_rag_export
        elif self.enable_rag and self.rag:

            self.rag.export_to_json(
                f"{export_dir}/rag_knowledge_base.json"
            )
            results['rag_kb'] = f"{export_dir}/rag_knowledge_base.json"


        if self.enable_medical_systems and self.medical_coordinator:
            try:
                medical_export = self.medical_coordinator.export_all_knowledge(
                    f"{export_dir}/medical_systems"
                )
                results['medical_systems'] = medical_export
            except Exception as e:
                print(f"[Export] Medical systems export failed: {e}")


        if self.unified_reflection:
            try:
                unified_stats = self.unified_reflection.get_system_statistics()
                with open(f"{export_dir}/unified_reflection_stats.json", 'w', encoding='utf-8') as f:
                    json.dump(unified_stats, f, ensure_ascii=False, indent=2)
                results['unified_reflection'] = f"{export_dir}/unified_reflection_stats.json"
            except Exception as e:
                print(f"[Export] Unified reflection export failed: {e}")


        if self.enable_hybrid_memory_search and self.hybrid_memory_search:
            try:
                print("[Agent] Exporting hybrid search cache...")


                self.hybrid_memory_search.shutdown()


                import shutil
                hybrid_source_dir = self.hybrid_memory_search.memory_dir
                hybrid_export_dir = f"{export_dir}/hybrid_search_cache"

                if os.path.exists(hybrid_source_dir):
                    shutil.copytree(hybrid_source_dir, hybrid_export_dir, dirs_exist_ok=True)
                    results['hybrid_search_cache'] = hybrid_export_dir
                    print(f"[Agent] Hybrid search cache exported to {hybrid_export_dir}")


                    hybrid_stats = {
                        'embedding_model': self.hybrid_memory_search.embedding_model,
                        'dimension': self.hybrid_memory_search.metadata.dimension,
                        'enable_semantic': self.hybrid_memory_search.enable_semantic,
                        'semantic_weight': self.hybrid_search_semantic_weight,
                        'total_memories': len(self.hybrid_memory_search.embedding_cache),
                        'faiss_index_size': self.hybrid_memory_search.faiss_index.ntotal if self.hybrid_memory_search.faiss_index else 0,
                        'text_embedding_cache_size': len(self.hybrid_memory_search.text_to_embedding),
                        'dedup_cache_size': len(self.hybrid_memory_search.dedup_cache)
                    }

                    with open(f"{export_dir}/hybrid_search_stats.json", 'w', encoding='utf-8') as f:
                        json.dump(hybrid_stats, f, ensure_ascii=False, indent=2)
                    results['hybrid_search_stats'] = f"{export_dir}/hybrid_search_stats.json"
                else:
                    print(f"[Agent] Hybrid search directory not found: {hybrid_source_dir}")

            except Exception as e:
                print(f"[Export] Hybrid search cache export failed: {e}")
                traceback.print_exc()

        return results


    def unlearn_qa(self, qa_ids: list, dry_run: bool = False, delete_mode: str = 'soft'):


        if not qa_ids:
            return {
                'success': False,
                'error': 'qa_ids cannot be empty',
                'blocked_count': 0
            }

        if not isinstance(qa_ids, (list, tuple)):
            return {
                'success': False,
                'error': f'qa_ids must be list or tuple, got {type(qa_ids)}',
                'blocked_count': 0
            }

        try:
            from sbu.memory.unlearning.unlearning_coordinator import UnlearningCoordinator

            kg = getattr(self.memory_system, 'knowledge_graph', None) if hasattr(self, 'memory_system') else None


            memory_dir = getattr(getattr(self, "memory_system", None), "storage_dir", str(OUTPUT / "memory"))

            coordinator = UnlearningCoordinator(
                base_dir=memory_dir,
                memory_system=getattr(self, 'memory_system', None),
                hybrid_search=getattr(self, 'hybrid_memory_search', None),
                reflection_system=getattr(self, 'unified_reflection', None),
                kg=kg,
                memory_dir=memory_dir
            )

            result = coordinator.execute_unlearning(list(qa_ids), dry_run=dry_run, delete_mode=delete_mode)


            if isinstance(result, dict):
                return {
                    'success': True,
                    **result
                }
            else:

                response = {
                    'success': True,
                    'op_id': getattr(result, 'op_id', 'unknown'),
                    'state': getattr(result, 'state', 'unknown'),
                    'blocked_count': getattr(result, 'blocked_count', 0),
                    'manifest': getattr(result, 'manifest', {}),
                    'derived_chain': getattr(result, 'derived_chain', {}),
                }


                cleanup_result = getattr(result, 'cleanup_result', None)
                if cleanup_result:
                    response['cleanup'] = {
                        'success': getattr(cleanup_result, 'success', False),
                        'memories_deleted': getattr(cleanup_result, 'memories_deleted', 0),
                        'vectors_deleted': getattr(cleanup_result, 'vectors_deleted', 0),
                        'kg_nodes_deleted': getattr(cleanup_result, 'kg_nodes_deleted', 0),
                        'error': getattr(cleanup_result, 'error', None)
                    }


                compaction_result = getattr(result, 'compaction_result', None)
                if compaction_result:
                    response['compaction'] = {
                        'triggered': True,
                        'faiss_rebuilt': getattr(compaction_result, 'faiss_rebuilt', False),
                        'archived_ops': getattr(compaction_result, 'archived_ops', 0)
                    }
                else:
                    response['compaction'] = {
                        'triggered': False,
                        'faiss_rebuilt': False,
                        'archived_ops': 0
                    }

                return response

        except ImportError as e:
            return {
                'success': False,
                'error': f'Unlearning module not available: {e}',
                'blocked_count': 0
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'traceback': traceback.format_exc(),
                'blocked_count': 0
            }

    def _get_embedding_model_name(self):
        return "text-embedding-ada-002"

    def _get_openai_client(self):

        try:
            import openai

            if hasattr(self, 'api_key'):
                client = openai.OpenAI(api_key=self.api_key)
            else:

                client = openai.OpenAI()
            return client
        except Exception as e:
            print(f"[Agent] Failed to create OpenAI client: {e}")
            return None

    def sync_memories_to_hybrid_search(self):

        if not self.enable_hybrid_memory_search or not self.hybrid_memory_search:
            return False

        print("[Agent] Syncing existing memories to hybrid search system...")
        return self._replay_memories_to_hybrid_search(is_initial_sync=True)

    def _replay_memories_to_hybrid_search(self, is_initial_sync: bool = False):


        if not self.enable_hybrid_memory_search or not self.hybrid_memory_search:
            return False

        operation_type = "Initial sync" if is_initial_sync else "Memory replay"
        print(f"[Agent] {operation_type} to hybrid search system...")

        try:

            all_memories = None
            if hasattr(self.memory_system, 'get_all_memories'):
                all_memories = self.memory_system.get_all_memories()
            elif hasattr(self.memory_system, 'storage') and hasattr(self.memory_system.storage, 'memories'):

                all_memories = self.memory_system.storage.memories

            if not all_memories:
                print(f"[Agent] No memories found to replay")
                return True

            sync_count = 0
            failed_count = 0


            total_memories = len(all_memories)
            print(f"[Agent] Starting to sync {total_memories} memories to hybrid search...")

            for memory_id, memory_data in tqdm(all_memories.items(),
                                               total=total_memories,
                                               desc="Syncing memories",
                                               ncols=100):
                try:
                    content = ''
                    if isinstance(memory_data, dict):
                        content = memory_data.get('content', '')
                    elif hasattr(memory_data, 'content'):
                        content = memory_data.content
                    else:
                        content = str(memory_data)

                    if content:

                        result = self.hybrid_memory_search.add_memory(
                            memory_id=memory_id,
                            content=content,
                            force_add=True,
                            force_add_skip_dedup_update=False
                        )
                        if result and result.get('success'):
                            sync_count += 1
                        else:
                            failed_count += 1
                            print(f"[Agent] Failed to replay memory {memory_id}: {result.get('reason', 'unknown')}")

                except Exception as e:
                    failed_count += 1
                    print(f"[Agent] Exception replaying memory {memory_id}: {e}")

            print(f"[Agent] {operation_type} completed: {sync_count} succeeded, {failed_count} failed")


            if sync_count > 0:
                try:
                    self.hybrid_memory_search.shutdown()
                    print(f"[Agent] Persisted {sync_count} replayed memories")
                except Exception as e:
                    print(f"[Agent] Failed to persist replayed memories: {e}")

            return failed_count == 0

        except Exception as e:
            print(f"[Agent] {operation_type} failed with exception: {e}")
            traceback.print_exc()
            return False

    def add_memory_to_hybrid_search(self, memory_id: str, content: str, force_add: bool = False):


        if not self.enable_hybrid_memory_search or not self.hybrid_memory_search:
            return {'success': False, 'reason': 'Hybrid search not available', 'need_replay': False}

        try:
            result = self.hybrid_memory_search.add_memory(
                memory_id=memory_id,
                content=content,
                force_add=force_add
            )


            if result and result.get('need_replay'):
                print("[Agent] Hybrid search detected dimension change, triggering memory replay...")
                replay_success = self._replay_memories_to_hybrid_search()
                if replay_success:
                    print("[Agent] Memory replay completed successfully")

                    result['need_replay'] = False
                    result['replay_completed'] = True
                else:
                    print("[Agent] Memory replay failed, manual intervention may be needed")

            return result

        except Exception as e:
            print(f"[Agent] Failed to add memory to hybrid search: {e}")
            return {'success': False, 'reason': f'Exception: {e}', 'need_replay': False}

    def search_memories_hybrid(self, query: str, memory_contents: dict, top_k: int = 5):

        if not self.enable_hybrid_memory_search or not self.hybrid_memory_search:
            return []

        return self.hybrid_memory_search.search(
            query=query,
            memory_contents=memory_contents,
            top_k=top_k,
            semantic_weight=self.hybrid_search_semantic_weight
        )


def create_memory_agent(role: str = 'medical expert',
                       instruction: str = None,
                       model_info: str = 'gpt-4o-mini',
                       memory_dir: str = str(OUTPUT / "memory"),
                       enable_memory: bool = True,
                       enable_rag: bool = True,
                       enable_dual_rag: bool = False,
                       enable_ikraph: bool = True,
                       enable_medrag: bool = True,
                       enable_medical_systems: bool = True,
                       enable_medical_reflection: bool = True,
                       enable_general_reflection: bool = True,
                       enable_hybrid_memory_search: bool = True,
                       hybrid_search_semantic_weight: float = 0.7,
                       readonly: bool = False
                       ) -> MemoryEnhancedAgent:


    if instruction is None:
        instruction = f'You are a helpful {role}.'

    agent = MemoryEnhancedAgent(
        instruction=instruction,
        role=role,
        model_info=model_info,
        memory_dir=memory_dir,
        enable_memory=enable_memory,
        enable_rag=enable_rag,
        enable_dual_rag=enable_dual_rag,
        enable_ikraph=enable_ikraph,
        enable_medrag=enable_medrag,
        enable_medical_systems=enable_medical_systems,
        enable_medical_reflection=enable_medical_reflection,
        enable_general_reflection=enable_general_reflection,
        enable_hybrid_memory_search=enable_hybrid_memory_search,
        hybrid_search_semantic_weight=hybrid_search_semantic_weight,
        readonly=readonly
    )

    return agent
