import os
import json
import pickle
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict
import time


@dataclass
class iKraphEntity:

    biokdeid: str
    entity_type: str
    subtype: str
    external_id: str
    official_name: str
    common_name: str
    species: List[str]


@dataclass
class iKraphRelation:

    relation_id: str
    node_one_id: str
    node_two_id: str
    relation_type: str
    source: str
    probability: float
    score: float
    correlation_type: int


class iKraphLoader:


    def __init__(self, data_dir: str = os.environ.get("IKRAPH_DIR", "data/ikraph")):


        self.data_dir = data_dir
        self.entities = {}  # biokdeid -> iKraphEntity
        self.relations = {}  # relation_id -> iKraphRelation
        self.entity_index = defaultdict(list)  # type -> [biokdeid]
        self.name_index = defaultdict(list)  # name -> [biokdeid]
        self.relation_types = {}  # intRep -> relation info


        self.relations_by_entity = defaultdict(list)  # biokdeid -> [relation_id]

        self.loaded = False

        print(f"[iKraph] Initializing loader for {data_dir}")
        self._verify_data_files()

    def _verify_data_files(self):

        required_files = [
            "NER_ID_dict_cap_final.json",
            "DBRelations.json",
            "RelTypeInt.json"
        ]

        missing_files = []
        for filename in required_files:
            filepath = os.path.join(self.data_dir, filename)
            if not os.path.exists(filepath):
                missing_files.append(filename)

        if missing_files:
            raise FileNotFoundError(f"Missing iKraph data files: {missing_files}")

        print(f"[iKraph] All required data files found")

    def load_relation_types(self):

        print(f"[iKraph] Loading relation types...")

        filepath = os.path.join(self.data_dir, "RelTypeInt.json")
        with open(filepath, 'r', encoding='utf-8') as f:
            relation_types = json.load(f)

        for rel_type in relation_types:
            self.relation_types[rel_type['intRep']] = {
                'name': rel_type['relType'],
                'correlation_types': rel_type['corType'],
                'precision': rel_type.get('relPrec', 0)
            }

        print(f"[iKraph] Loaded {len(self.relation_types)} relation types")

    def load_entities(self, limit: Optional[int] = None):


        print(f"[iKraph] Loading entities...")
        start_time = time.time()

        filepath = os.path.join(self.data_dir, "NER_ID_dict_cap_final.json")

        with open(filepath, 'r', encoding='utf-8') as f:
            entities_data = json.load(f)

        if limit:
            entities_data = entities_data[:limit]
            print(f"[iKraph] Loading limited to {limit} entities")

        for entity_data in entities_data:
            entity = iKraphEntity(
                biokdeid=entity_data['biokdeid'],
                entity_type=entity_data['type'],
                subtype=entity_data.get('subtype', 'NA'),
                external_id=entity_data.get('id', 'NA'),
                official_name=entity_data['official name'],
                common_name=entity_data['common name'],
                species=entity_data.get('species', ['NA', 'NA'])
            )

            self.entities[entity.biokdeid] = entity


            self.entity_index[entity.entity_type].append(entity.biokdeid)


            if entity.official_name and entity.official_name != 'NA':
                self.name_index[entity.official_name.lower()].append(entity.biokdeid)
            if entity.common_name and entity.common_name != 'NA' and entity.common_name != entity.official_name:
                self.name_index[entity.common_name.lower()].append(entity.biokdeid)

        elapsed = time.time() - start_time
        print(f"[iKraph] Loaded {len(self.entities)} entities in {elapsed:.2f}s")
        print(f"[iKraph] Entity types: {list(self.entity_index.keys())}")

    def load_relations(self, limit: Optional[int] = None):


        print(f"[iKraph] Loading relations...")
        start_time = time.time()

        filepath = os.path.join(self.data_dir, "DBRelations.json")


        relations_loaded = 0

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                print(f"[iKraph] Loading JSON array...")


                f.seek(0)
                first_char = f.read(1)
                if first_char == '[':

                    f.seek(0)


                    content = f.read()
                    relations_data = json.loads(content)

                    print(f"[iKraph] Found {len(relations_data)} total relations")


                    if limit:
                        relations_data = relations_data[:limit]
                        print(f"[iKraph] Processing first {len(relations_data)} relations")

                    for relation_data in relations_data:
                        try:
                            relation = iKraphRelation(
                                relation_id=relation_data['relID'],
                                node_one_id=relation_data['node_one_id'],
                                node_two_id=relation_data['node_two_id'],
                                relation_type=relation_data['relationship_type'],
                                source=relation_data['source'],
                                probability=float(relation_data.get('prob', 0.0)),
                                score=float(relation_data.get('score', 0.0)),
                                correlation_type=int(relation_data.get('correlation_type', 0))
                            )

                            self.relations[relation.relation_id] = relation


                            self.relations_by_entity[relation.node_one_id].append(relation.relation_id)
                            self.relations_by_entity[relation.node_two_id].append(relation.relation_id)

                            relations_loaded += 1

                            if relations_loaded % 50000 == 0:
                                print(f"[iKraph] Processed {relations_loaded} relations...")

                        except (KeyError, ValueError) as e:
                            print(f"[iKraph] Skipping invalid relation: {e}")
                            continue

        except (json.JSONDecodeError, MemoryError) as e:
            print(f"[iKraph] Skipping relation data after a loading error: {e}")
            relations_loaded = 0

        elapsed = time.time() - start_time
        print(f"[iKraph] Loaded {len(self.relations)} relations in {elapsed:.2f}s")

    def load_all(self, entity_limit: Optional[int] = None, relation_limit: Optional[int] = None):


        print(f"[iKraph] Loading complete knowledge graph...")


        self.load_relation_types()


        self.load_entities(limit=entity_limit)


        self.load_relations(limit=relation_limit)

        self.loaded = True
        print(f"[iKraph] Knowledge graph loaded successfully!")
        print(f"[iKraph] Total entities: {len(self.entities)}")
        print(f"[iKraph] Total relations: {len(self.relations)}")

    def search_entities_by_name(self, query: str, limit: int = 10) -> List[iKraphEntity]:


        if not self.loaded:
            return []

        query_lower = query.lower()
        results = []


        if query_lower in self.name_index:
            for biokdeid in self.name_index[query_lower][:limit]:
                results.append(self.entities[biokdeid])


        if len(results) < limit:
            for name, biokdeids in self.name_index.items():
                if query_lower in name and len(results) < limit:
                    for biokdeid in biokdeids:
                        if self.entities[biokdeid] not in results:
                            results.append(self.entities[biokdeid])
                            if len(results) >= limit:
                                break

        return results[:limit]

    def search_entities_by_type(self, entity_type: str, limit: int = 10) -> List[iKraphEntity]:


        if not self.loaded or entity_type not in self.entity_index:
            return []

        biokdeids = self.entity_index[entity_type][:limit]
        return [self.entities[biokdeid] for biokdeid in biokdeids]

    def get_entity_relations(self, biokdeid: str, relation_types: Optional[List[str]] = None) -> List[iKraphRelation]:


        if not self.loaded or biokdeid not in self.relations_by_entity:
            return []

        relation_ids = self.relations_by_entity[biokdeid]
        relations = [self.relations[rid] for rid in relation_ids if rid in self.relations]

        if relation_types:
            relations = [r for r in relations if r.relation_type in relation_types]

        return relations

    def find_paths(self, start_entity: str, end_entity: str, max_depth: int = 3) -> List[List[str]]:


        if not self.loaded:
            return []

        paths = []
        visited = set()

        def dfs(current: str, target: str, path: List[str], depth: int):
            if depth > max_depth:
                return

            if current == target:
                paths.append(path.copy())
                return

            if current in visited:
                return

            visited.add(current)


            relations = self.get_entity_relations(current)
            for relation in relations:
                next_entity = relation.node_two_id if relation.node_one_id == current else relation.node_one_id
                if next_entity not in path:
                    path.append(next_entity)
                    dfs(next_entity, target, path, depth + 1)
                    path.pop()

            visited.remove(current)

        dfs(start_entity, end_entity, [start_entity], 0)
        return paths

    def get_related_entities(self, biokdeid: str, relation_types: Optional[List[str]] = None, limit: int = 10) -> List[Tuple[iKraphEntity, iKraphRelation]]:


        relations = self.get_entity_relations(biokdeid, relation_types)

        related = []
        for relation in relations[:limit]:
            related_id = relation.node_two_id if relation.node_one_id == biokdeid else relation.node_one_id
            if related_id in self.entities:
                related.append((self.entities[related_id], relation))

        return related

    def get_statistics(self) -> Dict[str, Any]:

        if not self.loaded:
            return {'loaded': False}

        entity_type_counts = {k: len(v) for k, v in self.entity_index.items()}
        relation_type_counts = defaultdict(int)

        for relation in self.relations.values():
            relation_type_counts[relation.relation_type] += 1

        return {
            'loaded': True,
            'total_entities': len(self.entities),
            'total_relations': len(self.relations),
            'entity_types': entity_type_counts,
            'relation_types': dict(relation_type_counts),
            'available_relation_names': [info['name'] for info in self.relation_types.values()]
        }

    def save_cache(self, cache_path: str):

        print(f"[iKraph] Saving cache to {cache_path}...")

        cache_data = {
            'entities': self.entities,
            'relations': self.relations,
            'entity_index': dict(self.entity_index),
            'name_index': dict(self.name_index),
            'relation_types': self.relation_types,
            'relations_by_entity': dict(self.relations_by_entity)
        }

        with open(cache_path, 'wb') as f:
            pickle.dump(cache_data, f)

        print(f"[iKraph] Cache saved successfully")

    def load_cache(self, cache_path: str) -> bool:

        if not os.path.exists(cache_path):
            return False

        print(f"[iKraph] Loading from cache {cache_path}...")

        try:
            with open(cache_path, 'rb') as f:
                cache_data = pickle.load(f)

            self.entities = cache_data['entities']
            self.relations = cache_data['relations']
            self.entity_index = defaultdict(list, cache_data['entity_index'])
            self.name_index = defaultdict(list, cache_data['name_index'])
            self.relation_types = cache_data['relation_types']
            self.relations_by_entity = defaultdict(list, cache_data['relations_by_entity'])

            self.loaded = True
            print(f"[iKraph] Loaded from cache successfully!")
            print(f"[iKraph] Total entities: {len(self.entities)}")
            print(f"[iKraph] Total relations: {len(self.relations)}")

            return True

        except Exception as e:
            print(f"[iKraph] Failed to load cache: {e}")
            return False


def create_ikraph_loader(data_dir: str = os.environ.get("IKRAPH_DIR", "data/ikraph"), use_cache: bool = True,
                        entity_limit: Optional[int] = None, relation_limit: Optional[int] = None) -> iKraphLoader:


    loader = iKraphLoader(data_dir)

    cache_path = os.path.join(data_dir, f"ikraph_cache_{entity_limit or 'full'}_{relation_limit or 'full'}.pkl")

    if use_cache and loader.load_cache(cache_path):
        return loader


    loader.load_all(entity_limit=entity_limit, relation_limit=relation_limit)

    if use_cache:
        loader.save_cache(cache_path)

    return loader
