from typing import List, Dict


class FindingEngine:
    def __init__(self, memory_system=None, hybrid_search=None, reflection_system=None, kg=None):

        self.memory_system = memory_system
        self.hybrid_search = hybrid_search
        self.reflection_system = reflection_system
        self.kg = kg

    def find_targets(self, qa_ids: List[str]) -> Dict:


        qa_ids = list(dict.fromkeys(qa_ids))
        manifest = {
            "qa_ids": qa_ids,
            "memory_ids": qa_ids,
        }
        return manifest
