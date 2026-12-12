import json
import os
import hashlib
from typing import List, Dict, Set, Optional
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class DerivedRelation:

    source_id: str
    derived_id: str
    derived_type: str  # 'reflection', 'kg_entity', 'kg_relation', 'semantic'
    metadata: Dict = None

    def to_dict(self):
        return {
            'source_id': self.source_id,
            'derived_id': self.derived_id,
            'derived_type': self.derived_type,
            'metadata': self.metadata or {}
        }


class DerivedChainTracker:


    def __init__(self, base_dir: str):


        self.base_dir = base_dir
        self.chain_file = os.path.join(base_dir, "derived_chains.json")

        # source_id -> {derived_type -> [derived_ids]}
        self.source_to_derived: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))

        # derived_id -> source_id
        self.derived_to_source: Dict[str, str] = {}


        self.derived_metadata: Dict[str, Dict] = {}

        self._load()

    def _load(self):

        if not os.path.exists(self.chain_file):
            return

        try:
            with open(self.chain_file, 'r') as f:
                data = json.load(f)


            for source_id, derived_map in data.get('source_to_derived', {}).items():
                for derived_type, derived_ids in derived_map.items():
                    self.source_to_derived[source_id][derived_type] = derived_ids


            self.derived_to_source = data.get('derived_to_source', {})


            self.derived_metadata = data.get('derived_metadata', {})

        except Exception as e:
            print(f"[DerivedChainTracker] Failed to load chains: {e}")

    def _save(self):

        os.makedirs(self.base_dir, exist_ok=True)

        data = {
            'source_to_derived': {
                source_id: dict(derived_map)
                for source_id, derived_map in self.source_to_derived.items()
            },
            'derived_to_source': self.derived_to_source,
            'derived_metadata': self.derived_metadata
        }

        with open(self.chain_file, 'w') as f:
            json.dump(data, f, indent=2)
    def _unique_derived_id(self, derived_id: str, source_id: str) -> str:

        existing = self.derived_to_source.get(derived_id)
        if existing is None or existing == source_id:
            return derived_id

        suffix = hashlib.sha1(f"{derived_id}|{source_id}".encode()).hexdigest()[:8]
        candidate = f"{derived_id}__{suffix}"

        i = 2
        while candidate in self.derived_to_source and self.derived_to_source[candidate] != source_id:
            candidate = f"{derived_id}__{suffix}__{i}"
            i += 1
        return candidate

    def add_derived_relation(self, source_id: str, derived_id: str, derived_type: str, metadata: Dict = None):


        effective_id = self._unique_derived_id(derived_id, source_id)


        if effective_id in self.source_to_derived[source_id].get(derived_type, []):
            return effective_id


        self.source_to_derived[source_id][derived_type].append(effective_id)
        self.derived_to_source[effective_id] = source_id


        if metadata is None:
            metadata = {}
        if effective_id != derived_id:
            metadata = {**metadata, "_alias": derived_id}
            print(f"[DerivedChainTracker] Renamed '{derived_id}' to '{effective_id}' for source {source_id}")
        if metadata:
            self.derived_metadata[effective_id] = metadata

        self._save()
        return effective_id

    def remove_source(self, source_id: str) -> Dict[str, List[str]]:


        if source_id not in self.source_to_derived:
            return {}


        derived_map = dict(self.source_to_derived[source_id])


        for derived_type, derived_ids in derived_map.items():
            for derived_id in derived_ids:
                if self.derived_to_source.get(derived_id) == source_id:
                    del self.derived_to_source[derived_id]


        del self.source_to_derived[source_id]

        self._save()

        return derived_map

    def get_derived_chain(self, source_id: str) -> Dict[str, List[str]]:


        if source_id not in self.source_to_derived:
            return {}

        return {
            derived_type: list(derived_ids)
            for derived_type, derived_ids in self.source_to_derived[source_id].items()
        }

    def get_source(self, derived_id: str) -> Optional[str]:


        return self.derived_to_source.get(derived_id)

    def get_all_derived_recursive(self, source_ids: List[str], visited: Set[str] = None) -> Dict[str, List[str]]:


        if visited is None:
            visited = set()

        all_derived = defaultdict(list)

        for source_id in source_ids:
            if source_id in visited:
                continue
            visited.add(source_id)


            derived_map = self.get_derived_chain(source_id)

            for derived_type, derived_ids in derived_map.items():
                all_derived[derived_type].extend(derived_ids)


                if derived_type in ['reflection', 'semantic']:

                    nested_derived = self.get_all_derived_recursive(derived_ids, visited)
                    for nested_type, nested_ids in nested_derived.items():
                        all_derived[nested_type].extend(nested_ids)


        return {
            derived_type: list(set(derived_ids))
            for derived_type, derived_ids in all_derived.items()
        }

    def get_stats(self) -> Dict:

        stats = {
            'total_sources': len(self.source_to_derived),
            'total_derived': len(self.derived_to_source),
            'by_type': defaultdict(int)
        }

        for source_id, derived_map in self.source_to_derived.items():
            for derived_type, derived_ids in derived_map.items():
                stats['by_type'][derived_type] += len(derived_ids)

        stats['by_type'] = dict(stats['by_type'])

        return stats

    def get_metadata(self, derived_id: str) -> Dict:


        return self.derived_metadata.get(derived_id, {})
