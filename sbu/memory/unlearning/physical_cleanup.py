from typing import List, Dict, Set, Optional
from dataclasses import dataclass


@dataclass
class CleanupResult:

    success: bool
    total_batches: int
    memories_deleted: int
    vectors_deleted: int
    kg_nodes_deleted: int
    error: Optional[str] = None


class PhysicalCleanup:


    def __init__(self,
                 memory_system=None,
                 hybrid_search=None,
                 kg=None,
                 kg_ref_counter=None,
                 operation_logger=None):


        self.memory_system = memory_system
        self.hybrid_search = hybrid_search
        self.kg = kg
        self.kg_ref_counter = kg_ref_counter
        self.logger = operation_logger

    def cleanup_in_batches(self,
                          manifest: Dict,
                          op_id: str,
                          batch_size: int = 100,
                          processed_batches: Set[int] = None) -> CleanupResult:


        if processed_batches is None:
            if self.logger:

                processed_batches = self.logger.recover_batches(
                    op_id, phase="cleanup", batch_type="memory_deletion"
                )
            else:
                processed_batches = set()

        memories_deleted = 0
        vectors_deleted = 0
        kg_nodes_deleted = 0
        total_batches = 0

        try:

            memory_ids = manifest.get("memory_ids", [])
            if memory_ids:
                result = self._cleanup_memories_in_batches(
                    memory_ids, op_id, batch_size, processed_batches
                )
                memories_deleted = result["deleted"]
                total_batches = result["batches"]


            if self.hybrid_search and memory_ids:
                vectors_deleted = self._cleanup_vectors(memory_ids)


            derived_chain = manifest.get("derived_chain", {})
            if derived_chain and self.kg_ref_counter:
                kg_nodes_deleted = self._cleanup_zero_ref_kg_nodes()

            return CleanupResult(
                success=True,
                total_batches=total_batches,
                memories_deleted=memories_deleted,
                vectors_deleted=vectors_deleted,
                kg_nodes_deleted=kg_nodes_deleted
            )

        except Exception as e:
            return CleanupResult(
                success=False,
                total_batches=total_batches,
                memories_deleted=memories_deleted,
                vectors_deleted=vectors_deleted,
                kg_nodes_deleted=kg_nodes_deleted,
                error=str(e)
            )

    def _cleanup_memories_in_batches(self,
                                     memory_ids: List[str],
                                     op_id: str,
                                     batch_size: int,
                                     processed_batches: Set[int]) -> Dict:


        deleted_count = 0
        batch_id = 0

        for i in range(0, len(memory_ids), batch_size):

            if batch_id in processed_batches:
                batch_id += 1
                continue

            batch = memory_ids[i:i+batch_size]


            if self.memory_system:
                batch_deleted = self._delete_memories_from_system(batch)
                deleted_count += batch_deleted
            else:

                deleted_count += len(batch)


            if self.logger:
                self.logger.append_wal(
                    op_id,
                    phase="cleanup",
                    batch_type="memory_deletion",
                    processed_ids=batch,
                    batch_id=batch_id
                )

            batch_id += 1

        return {"deleted": deleted_count, "batches": batch_id}

    def _delete_memories_from_system(self, memory_ids: List[str]) -> int:


        if not self.memory_system:
            return 0

        deleted = 0


        if hasattr(self.memory_system, 'delete_memories'):

            try:
                deleted += int(self.memory_system.delete_memories(memory_ids))
            except Exception as e:
                print(f"[PhysicalCleanup] Batch delete failed: {e}, trying individual delete")

                for mem_id in memory_ids:
                    if hasattr(self.memory_system, 'delete_memory'):
                        try:
                            self.memory_system.delete_memory(mem_id)
                            deleted += 1
                        except Exception as e2:
                            print(f"[PhysicalCleanup] Failed to delete {mem_id}: {e2}")
        elif hasattr(self.memory_system, 'delete_memory'):

            for mem_id in memory_ids:
                try:
                    self.memory_system.delete_memory(mem_id)
                    deleted += 1
                except Exception as e:
                    print(f"[PhysicalCleanup] Failed to delete {mem_id}: {e}")
        else:
            print("[PhysicalCleanup] Warning: memory_system has no delete method")

        return deleted

    def _cleanup_vectors(self, memory_ids: List[str]) -> int:


        if not self.hybrid_search:
            return 0


        if hasattr(self.hybrid_search, 'remove_memories'):
            try:
                deleted = self.hybrid_search.remove_memories(memory_ids)
                return deleted
            except Exception as e:
                print(f"[PhysicalCleanup] remove_memories failed: {e}, fallback to manual cleanup")


        if hasattr(self.hybrid_search, 'embedding_cache'):
            cache = self.hybrid_search.embedding_cache
            deleted = 0

            for mem_id in memory_ids:
                if mem_id in cache:
                    del cache[mem_id]
                    deleted += 1


            if hasattr(self.hybrid_search, '_rebuild_faiss_index'):
                try:
                    self.hybrid_search._rebuild_faiss_index()
                except Exception as e:
                    print(f"[PhysicalCleanup] Failed to rebuild FAISS index: {e}")


            if hasattr(self.hybrid_search, '_save_persistent_data'):
                try:
                    self.hybrid_search._save_persistent_data()
                except Exception as e:
                    print(f"[PhysicalCleanup] Failed to save persistent data: {e}")

            return deleted

        return 0

    def _cleanup_zero_ref_kg_nodes(self) -> int:


        if not self.kg_ref_counter:
            return 0


        if hasattr(self.kg_ref_counter, 'pop_zero_ref_nodes'):
            zero_ref = self.kg_ref_counter.pop_zero_ref_nodes()
        else:
            zero_ref = self.kg_ref_counter.get_zero_ref_nodes()

        entities = zero_ref.get("entities", [])
        relations = zero_ref.get("relations", [])

        deleted = 0


        if self.kg and hasattr(self.kg, 'mark_as_deleted'):

            try:
                self.kg.mark_as_deleted(entity_ids=entities, relation_keys=relations)
                deleted = len(entities) + len(relations)
            except Exception as e:
                print(f"[PhysicalCleanup] Failed to mark KG nodes as deleted: {e}")
        else:

            if entities or relations:
                print(f"[PhysicalCleanup] KG nodes to delete: {len(entities)} entities, {len(relations)} relations")


        return deleted

    def get_cleanup_stats(self) -> Dict:


        stats = {
            "memory_system_available": self.memory_system is not None,
            "hybrid_search_available": self.hybrid_search is not None,
            "kg_available": self.kg is not None,
            "kg_ref_counter_available": self.kg_ref_counter is not None
        }


        if self.kg_ref_counter:
            stats["kg_refcount_stats"] = self.kg_ref_counter.get_stats()

        return stats
