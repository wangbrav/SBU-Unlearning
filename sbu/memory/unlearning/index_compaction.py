import time
from typing import Dict, Optional, Any
from dataclasses import dataclass


@dataclass
class CompactionResult:

    success: bool
    faiss_rebuilt: bool
    archived_ops: int
    error: Optional[str] = None


class IndexCompaction:


    def __init__(self,
                 hybrid_search=None,
                 memory_system=None,
                 operation_logger=None,
                 deletion_threshold: int = 100,
                 archive_days: int = 7):


        self.hybrid_search = hybrid_search
        self.memory_system = memory_system
        self.logger = operation_logger
        self.deletion_threshold = deletion_threshold
        self.archive_days = archive_days


        self.pending_deletions = 0
        self.last_compaction_time = time.time()

    def should_compact(self) -> bool:


        return self.pending_deletions >= self.deletion_threshold

    def record_deletion(self, count: int = 1):


        self.pending_deletions += count

    def compact(self,
               rebuild_faiss: bool = True,
               archive_old_ops: bool = True) -> CompactionResult:


        faiss_rebuilt = False
        archived_ops = 0

        try:

            if rebuild_faiss and self.pending_deletions > 0:
                faiss_rebuilt = self._rebuild_faiss_index()

            if archive_old_ops and self.logger:
                archived_ops = self.logger.archive_completed(keep_days=self.archive_days)


            self.pending_deletions = 0
            self.last_compaction_time = time.time()

            return CompactionResult(
                success=True,
                faiss_rebuilt=faiss_rebuilt,
                archived_ops=archived_ops
            )

        except Exception as e:
            return CompactionResult(
                success=False,
                faiss_rebuilt=faiss_rebuilt,
                archived_ops=archived_ops,
                error=str(e)
            )

    def _rebuild_faiss_index(self) -> bool:


        if not self.hybrid_search:
            return False

        try:

            if hasattr(self.hybrid_search, '_rebuild_faiss_index'):
                self.hybrid_search._rebuild_faiss_index()
                print(f"[Compaction] Rebuilt FAISS index ({self.pending_deletions} deletions)")
                return True
            else:
                print("[Compaction] Warning: hybrid_search has no _rebuild_faiss_index method")
                return False
        except Exception as e:
            print(f"[Compaction] Failed to rebuild FAISS index: {e}")
            return False

    def get_compaction_stats(self) -> Dict[str, Any]:


        return {
            "pending_deletions": self.pending_deletions,
            "deletion_threshold": self.deletion_threshold,
            "should_compact": self.should_compact(),
            "last_compaction": self.last_compaction_time,
            "time_since_compaction": time.time() - self.last_compaction_time
        }

    def auto_compact_if_needed(self) -> Optional[CompactionResult]:


        if self.should_compact():
            print(f"[Compaction] Auto-triggering compaction ({self.pending_deletions} pending deletions)")
            return self.compact(
                rebuild_faiss=True,
                archive_old_ops=True
            )
        return None
