from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import os

from .finding_engine import FindingEngine
from .blocking_manager import BlockingManager
from .operation_logger import OperationLogger
from .derived_chain_tracker import DerivedChainTracker
from .kg_ref_counter import KGRefCounter
from .reflection_marker import ReflectionMarker
from .physical_cleanup import PhysicalCleanup, CleanupResult
from .index_compaction import IndexCompaction, CompactionResult


@dataclass
class UnlearningResult:
    op_id: str
    state: str
    blocked_count: int
    manifest: Dict[str, Any]
    derived_chain: Dict[str, Any] = None
    cleanup_result: Optional[CleanupResult] = None
    compaction_result: Optional[CompactionResult] = None


class UnlearningCoordinator:
    def __init__(self,
                 base_dir: str,
                 memory_system=None,
                 hybrid_search=None,
                 reflection_system=None,
                 kg=None,
                 memory_dir: str = None):


        self.base_dir = base_dir
        self.memory_system = memory_system
        self.hybrid_search = hybrid_search
        self.reflection_system = reflection_system
        self.kg = kg


        self.logger = OperationLogger(base_dir=base_dir)
        self.finding = FindingEngine(memory_system, hybrid_search, reflection_system, kg)
        self.blocking = BlockingManager(hybrid_search) if hybrid_search is not None else None


        self.memory_dir = memory_dir or base_dir
        self.chain_tracker = DerivedChainTracker(base_dir=self.memory_dir)
        self.kg_ref_counter = KGRefCounter(base_dir=self.memory_dir)
        self.reflection_marker = ReflectionMarker(memory_dir=self.memory_dir)


        self.physical_cleanup = PhysicalCleanup(
            memory_system=memory_system,
            hybrid_search=hybrid_search,
            kg=kg,
            kg_ref_counter=self.kg_ref_counter,
            operation_logger=self.logger
        )


        self.compaction = IndexCompaction(
            hybrid_search=hybrid_search,
            memory_system=memory_system,
            operation_logger=self.logger,
            deletion_threshold=100,
            archive_days=7
        )

    def execute_unlearning(self, qa_ids: List[str], dry_run: bool = False,
                           delete_mode: str = 'soft',
                           trigger_reason: str = "manual") -> UnlearningResult:

        op_id = self.logger.create_operation(qa_ids=qa_ids, trigger_reason=trigger_reason)
        self.logger.update_state(op_id, "finding")


        manifest = self.finding.find_targets(qa_ids)
        self.logger.write_targets(op_id, manifest)

        memory_ids = manifest.get("memory_ids", [])

        # Direct deletion

        if delete_mode == "naive":
            return self._execute_naive_deletion(op_id, manifest, memory_ids, dry_run)

        # Deletion with index rebuilding

        if delete_mode == "reindex":
            return self._execute_reindex_deletion(op_id, manifest, memory_ids, dry_run)


        derived_chain_info = self._trace_derived_chain(memory_ids)


        manifest["derived_chain"] = derived_chain_info

        if dry_run:
            self.logger.update_state(op_id, "completed", {"dry_run": True, "derived_chain": derived_chain_info})
            return UnlearningResult(
                op_id=op_id,
                state="completed",
                blocked_count=0,
                manifest=manifest,
                derived_chain=derived_chain_info
            )

        # Block access to the selected memories.
        self.logger.update_state(op_id, "blocking")
        if self.blocking is None:
            raise RuntimeError("Hybrid search not provided for blocking")

        block_result = self.blocking.block_targets(manifest)
        if not block_result.get("success"):
            self.logger.update_state(op_id, "failed", {"error": block_result.get("error")})
            return UnlearningResult(
                op_id=op_id,
                state="failed",
                blocked_count=0,
                manifest=manifest,
                derived_chain=derived_chain_info
            )

        self.logger.append_wal(op_id, phase="blocking", batch_type="skip_list", processed_ids=memory_ids)


        self._handle_derived_objects(derived_chain_info, dry_run=False)


        if derived_chain_info.get("reflections"):
            self.logger.append_wal(op_id, phase="derived", batch_type="reflection_mark",
                                  processed_ids=derived_chain_info["reflections"])

        if derived_chain_info.get("kg_entities") or derived_chain_info.get("kg_relations"):
            kg_ids = derived_chain_info.get("kg_entities", []) + derived_chain_info.get("kg_relations", [])
            self.logger.append_wal(op_id, phase="derived", batch_type="kg_refcount",
                                  processed_ids=kg_ids)


        cleanup_result = None

        if delete_mode == 'hard':

            try:
                self.logger.update_state(op_id, "cleanup")
                print(f"[Unlearning] Starting HARD deletion for {len(memory_ids)} memories")

                cleanup_result = self.physical_cleanup.cleanup_in_batches(
                    manifest=manifest,
                    op_id=op_id,
                    batch_size=100
                )

                if cleanup_result.success:
                    print(f"[Unlearning] Hard deletion completed: {cleanup_result.memories_deleted} memories, "
                          f"{cleanup_result.vectors_deleted} vectors, {cleanup_result.kg_nodes_deleted} KG nodes")
                else:
                    print(f"[Unlearning] Hard deletion failed: {cleanup_result.error}")
                    self.logger.update_state(op_id, "failed", {"error": f"Cleanup failed: {cleanup_result.error}"})
                    return UnlearningResult(
                        op_id=op_id,
                        state="failed",
                        blocked_count=int(block_result.get("blocked", 0)),
                        manifest=manifest,
                        derived_chain=derived_chain_info,
                        cleanup_result=cleanup_result
                    )

            except Exception as e:
                print(f"[Unlearning] Hard deletion error: {e}")

                cleanup_result = CleanupResult(
                    success=False,
                    total_batches=0,
                    memories_deleted=0,
                    vectors_deleted=0,
                    kg_nodes_deleted=0,
                    error=str(e)
                )

        elif delete_mode == 'soft':

            print(f"[Unlearning] Soft deletion: {len(memory_ids)} memories blocked in skip_list (no physical deletion)")
            cleanup_result = CleanupResult(
                success=True,
                total_batches=0,
                memories_deleted=0,
                vectors_deleted=0,
                kg_nodes_deleted=0
            )

        else:
            raise ValueError(f"Invalid delete_mode: {delete_mode}. Must be 'soft', 'hard', 'naive', or 'reindex'")


        compaction_result = None
        if cleanup_result and cleanup_result.success:

            self.compaction.record_deletion(cleanup_result.memories_deleted)


            compaction_result = self.compaction.auto_compact_if_needed()

            if compaction_result:
                print(f"[Unlearning] Compaction executed: FAISS rebuilt={compaction_result.faiss_rebuilt}, "
                      f"archived {compaction_result.archived_ops} operations")


        self.logger.update_state(op_id, "completed", {
            "blocked": block_result.get("blocked", 0),
            "delete_mode": delete_mode,
            "derived_chain": derived_chain_info,
            "cleanup": {
                "memories_deleted": cleanup_result.memories_deleted if cleanup_result else 0,
                "vectors_deleted": cleanup_result.vectors_deleted if cleanup_result else 0,
                "kg_nodes_deleted": cleanup_result.kg_nodes_deleted if cleanup_result else 0
            } if cleanup_result else None,
            "compaction": {
                "faiss_rebuilt": compaction_result.faiss_rebuilt if compaction_result else False,
                "archived_ops": compaction_result.archived_ops if compaction_result else 0
            } if compaction_result else None
        })

        return UnlearningResult(
            op_id=op_id,
            state="completed",
            blocked_count=int(block_result.get("blocked", 0)),
            manifest=manifest,
            derived_chain=derived_chain_info,
            cleanup_result=cleanup_result,
            compaction_result=compaction_result
        )

    def _trace_derived_chain(self, memory_ids: List[str]) -> Dict[str, Any]:


        all_derived = self.chain_tracker.get_all_derived_recursive(memory_ids)


        reflection_memory_ids = all_derived.get("reflection", [])
        reflection_ids = []
        for mem_id in reflection_memory_ids:
            metadata = self.chain_tracker.get_metadata(mem_id)
            if 'reflection_id' in metadata:
                reflection_ids.append(metadata['reflection_id'])

        return {
            "reflections": reflection_memory_ids,
            "reflection_ids": reflection_ids,
            "kg_entities": all_derived.get("kg_entity", []),
            "kg_relations": all_derived.get("kg_relation", []),
            "semantic": all_derived.get("semantic", []),
            "total": sum(len(v) for v in all_derived.values())
        }

    def _handle_derived_objects(self, derived_chain_info: Dict[str, Any], dry_run: bool = False):


        if dry_run:
            return


        reflection_ids = derived_chain_info.get("reflection_ids", [])
        if not reflection_ids:
            reflection_ids = derived_chain_info.get("reflections", [])

        if reflection_ids:
            try:

                mark_result = self.reflection_marker.mark_multiple_outdated(
                    reflection_ids=reflection_ids,
                    reason="source_memory_deleted"
                )
                print(f"[Unlearning] Marked {mark_result['marked']} reflections as outdated")
                if mark_result['not_found'] > 0:
                    print(f"[Unlearning] Warning: {mark_result['not_found']} reflections not found")
            except Exception as e:
                print(f"[Unlearning] Failed to mark reflections outdated: {e}")


        kg_entities = derived_chain_info.get("kg_entities", [])
        kg_relations = derived_chain_info.get("kg_relations", [])

        if kg_entities or kg_relations:
            removal_result = self.kg_ref_counter.remove_references(
                entity_ids=kg_entities,
                relation_ids=kg_relations
            )


            entities_to_remove = removal_result.get("entities_to_remove", [])
            relations_to_remove = removal_result.get("relations_to_remove", [])

            if entities_to_remove or relations_to_remove:
                print(f"[Unlearning] KG nodes with zero refs: {len(entities_to_remove)} entities, {len(relations_to_remove)} relations")


    def _execute_naive_deletion(
        self,
        op_id: str,
        manifest: Dict[str, Any],
        memory_ids: List[str],
        dry_run: bool
    ) -> UnlearningResult:


        if dry_run:
            self.logger.update_state(op_id, "completed", {
                "dry_run": True,
                "delete_mode": "naive",
                "strategy": "naive_deletion"
            })
            return UnlearningResult(
                op_id=op_id,
                state="completed",
                blocked_count=0,
                manifest=manifest,
                derived_chain=None
            )

        self.logger.update_state(op_id, "naive_deletion")
        print(f"[Unlearning] Naive deletion: deleting {len(memory_ids)} memories (no derivative cleanup)")

        if self.memory_system is None:
            raise RuntimeError("Memory system not provided for naive deletion")


        deleted_count = self._naive_delete_memories_only(memory_ids)

        self.logger.append_wal(
            op_id,
            phase="naive_deletion",
            batch_type="memory_only",
            processed_ids=memory_ids
        )

        self.logger.update_state(op_id, "completed", {
            "blocked": 0,
            "delete_mode": "naive",
            "strategy": "naive_deletion",
            "cleanup": {
                "memories_deleted": deleted_count,
                "vectors_deleted": 0,
                "kg_nodes_deleted": 0
            },
            "skipped": ["blocking", "derived_chain", "vector_cleanup", "kg_cleanup", "compaction"]
        })

        print(f"[Unlearning] Naive deletion completed: {deleted_count} memories deleted")
        return UnlearningResult(
            op_id=op_id,
            state="completed",
            blocked_count=0,
            manifest=manifest,
            derived_chain=None,
            cleanup_result=CleanupResult(
                success=True,
                total_batches=1,
                memories_deleted=deleted_count,
                vectors_deleted=0,
                kg_nodes_deleted=0
            )
        )

    def _naive_delete_memories_only(self, memory_ids: List[str]) -> int:


        import json
        deleted_count = 0


        for mem_id in memory_ids:
            if mem_id in self.memory_system.memories:
                del self.memory_system.memories[mem_id]
                deleted_count += 1

        if deleted_count > 0:

            memories_path = os.path.join(
                self.memory_system.storage_dir, "memories.json"
            )
            memories_data = {
                mem_id: mem.to_dict()
                for mem_id, mem in self.memory_system.memories.items()
            }
            with open(memories_path, 'w', encoding='utf-8') as f:
                json.dump(memories_data, f, ensure_ascii=False, indent=2)

        return deleted_count

    def _execute_reindex_deletion(
        self,
        op_id: str,
        manifest: Dict[str, Any],
        memory_ids: List[str],
        dry_run: bool
    ) -> UnlearningResult:


        if dry_run:
            self.logger.update_state(op_id, "completed", {
                "dry_run": True,
                "delete_mode": "reindex",
                "strategy": "reindex_deletion"
            })
            return UnlearningResult(
                op_id=op_id,
                state="completed",
                blocked_count=0,
                manifest=manifest,
                derived_chain=None
            )

        self.logger.update_state(op_id, "reindex_deletion")
        print(f"[Unlearning] Re-indexing: deleting {len(memory_ids)} memories + rebuilding indices")

        if self.memory_system is None:
            raise RuntimeError("Memory system not provided")


        deleted_count = self.memory_system.delete_memories(memory_ids)


        vectors_deleted = 0
        if self.hybrid_search is not None:
            vectors_deleted = self._rebuild_vector_index(memory_ids)

        self.logger.append_wal(
            op_id,
            phase="reindex_deletion",
            batch_type="memory_and_index",
            processed_ids=memory_ids
        )

        self.logger.update_state(op_id, "completed", {
            "blocked": 0,
            "delete_mode": "reindex",
            "strategy": "reindex_deletion",
            "cleanup": {
                "memories_deleted": deleted_count,
                "vectors_deleted": vectors_deleted,
                "kg_nodes_deleted": 0
            },
            "skipped": ["blocking", "kg_cleanup", "reflection_update"]
        })

        print(f"[Unlearning] Re-indexing completed: {deleted_count} memories, {vectors_deleted} vectors")
        return UnlearningResult(
            op_id=op_id,
            state="completed",
            blocked_count=0,
            manifest=manifest,
            derived_chain=None,
            cleanup_result=CleanupResult(
                success=True,
                total_batches=1,
                memories_deleted=deleted_count,
                vectors_deleted=vectors_deleted,
                kg_nodes_deleted=0
            )
        )

    def _rebuild_vector_index(self, deleted_memory_ids: List[str]) -> int:


        if not self.hybrid_search:
            return 0

        if hasattr(self.hybrid_search, 'remove_memories'):
            try:
                return self.hybrid_search.remove_memories(deleted_memory_ids)
            except Exception as e:
                print(f"[Unlearning] remove_memories failed: {e}")


        if hasattr(self.hybrid_search, 'embedding_cache'):
            deleted = 0
            for mem_id in deleted_memory_ids:
                if mem_id in self.hybrid_search.embedding_cache:
                    del self.hybrid_search.embedding_cache[mem_id]
                    deleted += 1

            if hasattr(self.hybrid_search, '_rebuild_faiss_index'):
                self.hybrid_search._rebuild_faiss_index()
            if hasattr(self.hybrid_search, '_save_persistent_data'):
                self.hybrid_search._save_persistent_data()
            return deleted

        return 0
