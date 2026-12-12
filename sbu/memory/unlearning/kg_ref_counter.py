import json
import os
from typing import Dict, List, Set
from collections import defaultdict


class KGRefCounter:


    def __init__(self, base_dir: str):


        self.base_dir = base_dir
        self.refcount_file = os.path.join(base_dir, "kg_refcounts.json")

        # entity_id/relation_id -> ref_count
        self.entity_refs: Dict[str, int] = defaultdict(int)
        self.relation_refs: Dict[str, int] = defaultdict(int)


        self.pending_entities: Set[str] = set()
        self.pending_relations: Set[str] = set()

        self._load()

    def _load(self):

        if not os.path.exists(self.refcount_file):
            return

        try:
            with open(self.refcount_file, 'r') as f:
                data = json.load(f)

            self.entity_refs = defaultdict(int, data.get('entities', {}))
            self.relation_refs = defaultdict(int, data.get('relations', {}))


            self.pending_entities = set(data.get('pending_entities', []))
            self.pending_relations = set(data.get('pending_relations', []))

        except Exception as e:
            print(f"[KGRefCounter] Failed to load refcounts: {e}")

    def _save(self):

        os.makedirs(self.base_dir, exist_ok=True)

        data = {
            'entities': dict(self.entity_refs),
            'relations': dict(self.relation_refs),

            'pending_entities': list(self.pending_entities),
            'pending_relations': list(self.pending_relations)
        }

        with open(self.refcount_file, 'w') as f:
            json.dump(data, f, indent=2)

    def add_references(self, entity_ids: List[str] = None, relation_ids: List[str] = None):


        if entity_ids:
            for entity_id in entity_ids:
                self.entity_refs[entity_id] += 1

        if relation_ids:
            for relation_id in relation_ids:
                self.relation_refs[relation_id] += 1

        self._save()

    def remove_references(self, entity_ids: List[str] = None, relation_ids: List[str] = None) -> Dict:


        entities_to_remove = []
        relations_to_remove = []

        if entity_ids:
            for entity_id in entity_ids:
                if entity_id in self.entity_refs:
                    self.entity_refs[entity_id] -= 1


                    if self.entity_refs[entity_id] <= 0:
                        self.pending_entities.add(entity_id)
                        entities_to_remove.append(entity_id)
                        del self.entity_refs[entity_id]

        if relation_ids:
            for relation_id in relation_ids:
                if relation_id in self.relation_refs:
                    self.relation_refs[relation_id] -= 1


                    if self.relation_refs[relation_id] <= 0:
                        self.pending_relations.add(relation_id)
                        relations_to_remove.append(relation_id)
                        del self.relation_refs[relation_id]

        self._save()

        return {
            'entities_to_remove': entities_to_remove,
            'relations_to_remove': relations_to_remove
        }

    def get_refcount(self, entity_id: str = None, relation_id: str = None) -> int:


        if entity_id:
            return self.entity_refs.get(entity_id, 0)
        if relation_id:
            return self.relation_refs.get(relation_id, 0)
        return 0

    def get_zero_ref_nodes(self) -> Dict[str, List[str]]:


        return {
            'entities': list(self.pending_entities),
            'relations': list(self.pending_relations)
        }

    def pop_zero_ref_nodes(self) -> Dict[str, List[str]]:


        entities = list(self.pending_entities)
        relations = list(self.pending_relations)


        self.pending_entities.clear()
        self.pending_relations.clear()


        self._save()

        return {
            'entities': entities,
            'relations': relations
        }

    def batch_remove_references(self, batch: Dict[str, List[str]]) -> Dict:


        return self.remove_references(
            entity_ids=batch.get('entities', []),
            relation_ids=batch.get('relations', [])
        )

    def get_stats(self) -> Dict:

        return {
            'total_entities': len(self.entity_refs),
            'total_relations': len(self.relation_refs),
            'entity_refs_sum': sum(self.entity_refs.values()),
            'relation_refs_sum': sum(self.relation_refs.values()),
            'avg_entity_refs': sum(self.entity_refs.values()) / len(self.entity_refs) if self.entity_refs else 0,
            'avg_relation_refs': sum(self.relation_refs.values()) / len(self.relation_refs) if self.relation_refs else 0
        }

    def rebuild_from_chains(self, chain_tracker):


        self.entity_refs.clear()
        self.relation_refs.clear()


        for source_id, derived_map in chain_tracker.source_to_derived.items():

            if 'kg_entity' in derived_map:
                for entity_id in derived_map['kg_entity']:
                    self.entity_refs[entity_id] += 1


            if 'kg_relation' in derived_map:
                for relation_id in derived_map['kg_relation']:
                    self.relation_refs[relation_id] += 1

        self._save()
        print(f"[KGRefCounter] Rebuilt refcounts: {len(self.entity_refs)} entities, {len(self.relation_refs)} relations")
