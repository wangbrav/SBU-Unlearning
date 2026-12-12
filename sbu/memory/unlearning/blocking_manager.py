from typing import Dict, Any


class BlockingManager:
    def __init__(self, hybrid_search):
        self.hybrid_search = hybrid_search


        if not hasattr(self.hybrid_search, 'add_to_skip_list'):
            raise AttributeError("Hybrid search instance missing add_to_skip_list() method")

    def block_targets(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        memory_ids = list(set(manifest.get("memory_ids", [])))
        added = 0
        if memory_ids:
            try:
                added = self.hybrid_search.add_to_skip_list(memory_ids)
            except Exception as e:
                return {"success": False, "error": str(e), "blocked": 0}
        return {"success": True, "blocked": added}
