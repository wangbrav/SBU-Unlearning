import json
import pickle
import os
from typing import Dict, List, Optional, Tuple, Set, Any
from datetime import datetime
from dataclasses import dataclass, field
import networkx as nx
import numpy as np
import openai
import hashlib
import re

from sbu.paths import OUTPUT


def to_rel_key(source_id: str, relation_type: str, target_id: str) -> str:


    return f"{source_id}|{relation_type}|{target_id}"


def parse_rel_key(rel_key: str) -> Optional[Tuple[str, str, str]]:


    parts = rel_key.split('|')
    if len(parts) == 3:
        return (parts[0], parts[1], parts[2])
    return None


@dataclass
class Entity:

    id: str
    name: str
    entity_type: str
    properties: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    importance: float = 0.5
    embedding: Optional[np.ndarray] = None
    # Unlearning support
    ref_count: int = 0
    source_qa_ids: Set[str] = field(default_factory=set)
    deleted: bool = False


@dataclass
class Mention:

    id: str                          # mention_xxx
    concept_id: str
    session_id: str
    turn_id: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    source: str = "query"            # query/response
    context: str = ""
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Relation:

    source_id: str
    target_id: str
    relation_type: str
    properties: Dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0
    created_at: datetime = field(default_factory=datetime.now)
    # Unlearning support
    ref_count: int = 0
    source_qa_ids: Set[str] = field(default_factory=set)
    deleted: bool = False


class KnowledgeGraph:


    def __init__(self, graph_path: str = None, readonly: bool = False, llm_client=None):
        self.graph = nx.DiGraph()
        self.graph_path = graph_path
        self.readonly = readonly
        self.entity_index = {}
        self.relation_index = {}
        self.type_index = {}
        self.llm_client = llm_client


        self.mention_index = {}
        self.concept_mentions = {}
        self.session_mentions = {}


        self.communities = None
        self.community_summaries = {}

        if graph_path and os.path.exists(graph_path):
            self.load_graph()

    def add_entity(self, entity: Entity) -> str:


        self.graph.add_node(
            entity.id,
            name=entity.name,
            type=entity.entity_type,
            properties=entity.properties,
            created_at=entity.created_at.isoformat(),
            updated_at=entity.updated_at.isoformat(),
            importance=entity.importance
        )


        self.entity_index[entity.id] = entity


        if entity.entity_type not in self.type_index:
            self.type_index[entity.entity_type] = set()
        self.type_index[entity.entity_type].add(entity.id)

        return entity.id

    def add_relation(self, relation: Relation) -> Tuple[str, str]:


        if relation.source_id not in self.graph:
            raise ValueError(f"Source entity {relation.source_id} not found")
        if relation.target_id not in self.graph:
            raise ValueError(f"Target entity {relation.target_id} not found")


        if 'id' not in relation.properties:
            relation.properties['id'] = to_rel_key(
                relation.source_id,
                relation.relation_type,
                relation.target_id
            )


        self.graph.add_edge(
            relation.source_id,
            relation.target_id,
            type=relation.relation_type,
            properties=relation.properties,
            weight=relation.weight,
            created_at=relation.created_at.isoformat()
        )


        relation_key = (relation.source_id, relation.target_id, relation.relation_type)
        self.relation_index[relation_key] = relation

        return (relation.source_id, relation.target_id)

    def add_mention(self, mention: Mention) -> str:


        if mention.concept_id not in self.graph:
            raise ValueError(f"Concept {mention.concept_id} not found")


        self.graph.add_node(
            mention.id,
            type='mention',
            concept_id=mention.concept_id,
            session_id=mention.session_id,
            turn_id=mention.turn_id,
            timestamp=mention.timestamp.isoformat(),
            source=mention.source,
            context=mention.context,
            confidence=mention.confidence,
            metadata=mention.metadata
        )


        self.mention_index[mention.id] = mention


        if mention.concept_id not in self.concept_mentions:
            self.concept_mentions[mention.concept_id] = []
        self.concept_mentions[mention.concept_id].append(mention.id)


        if mention.session_id not in self.session_mentions:
            self.session_mentions[mention.session_id] = []
        self.session_mentions[mention.session_id].append(mention.id)


        self.graph.add_edge(
            mention.id,
            mention.concept_id,
            type='refers_to',
            weight=mention.confidence
        )

        return mention.id

    def get_entity(self, entity_id: str) -> Optional[Entity]:

        return self.entity_index.get(entity_id)

    def get_entities_by_type(self, entity_type: str) -> List[Entity]:

        entity_ids = self.type_index.get(entity_type, set())
        return [self.entity_index[eid] for eid in entity_ids if eid in self.entity_index]

    def get_mentions_by_concept(self, concept_id: str) -> List[Mention]:

        mention_ids = self.concept_mentions.get(concept_id, [])
        return [self.mention_index[mid] for mid in mention_ids if mid in self.mention_index]

    def get_mentions_by_session(self, session_id: str) -> List[Mention]:

        mention_ids = self.session_mentions.get(session_id, [])
        return [self.mention_index[mid] for mid in mention_ids if mid in self.mention_index]

    def get_neighbors(self, entity_id: str, relation_type: str = None, direction: str = 'both') -> List[str]:


        if entity_id not in self.graph:
            return []

        neighbors = []


        if direction in ['out', 'both']:
            for neighbor in self.graph.successors(entity_id):

                if neighbor in self.mention_index:
                    continue

                if neighbor in self.entity_index and self.entity_index[neighbor].deleted:
                    continue
                edge_data = self.graph[entity_id][neighbor]
                if edge_data.get('deleted'):
                    continue
                if relation_type is None or edge_data.get('type') == relation_type:
                    neighbors.append(neighbor)


        if direction in ['in', 'both']:
            for neighbor in self.graph.predecessors(entity_id):

                if neighbor in self.mention_index:
                    continue

                if neighbor in self.entity_index and self.entity_index[neighbor].deleted:
                    continue
                edge_data = self.graph[neighbor][entity_id]
                if edge_data.get('deleted'):
                    continue
                if relation_type is None or edge_data.get('type') == relation_type:
                    neighbors.append(neighbor)

        return list(set(neighbors))

    def get_subgraph(self, entity_ids: List[str], depth: int = 1) -> nx.DiGraph:


        subgraph_nodes = set(entity_ids)


        current_layer = set(entity_ids)
        for _ in range(depth):
            next_layer = set()
            for node in current_layer:
                if node in self.graph:
                    next_layer.update(self.graph.predecessors(node))
                    next_layer.update(self.graph.successors(node))
            subgraph_nodes.update(next_layer)
            current_layer = next_layer

        return self.graph.subgraph(subgraph_nodes).copy()

    def find_path(self, source: str, target: str, max_length: int = 5) -> Optional[List[str]]:

        if source not in self.graph or target not in self.graph:
            return None

        try:
            path = nx.shortest_path(self.graph, source, target, weight='weight')
            if len(path) <= max_length:
                return path
        except nx.NetworkXNoPath:
            pass

        return None

    def find_related_entities(self, entity_id: str, max_distance: int = 2) -> List[Tuple[str, int]]:


        if entity_id not in self.graph:
            return []


        valid_edges = [
            (u, v) for u, v, data in self.graph.edges(data=True)
            if not data.get('deleted', False)
        ]


        filtered_graph = self.graph.edge_subgraph(valid_edges).copy()


        if entity_id not in filtered_graph:

            return []


        distances = nx.single_source_shortest_path_length(filtered_graph.to_undirected(), entity_id, cutoff=max_distance)


        related = [
            (eid, dist) for eid, dist in distances.items()
            if eid != entity_id
            and eid not in self.mention_index
            and (eid not in self.entity_index or not self.entity_index[eid].deleted)
        ]
        return sorted(related, key=lambda x: x[1])

    def compute_entity_importance(self, method: str = 'pagerank') -> Dict[str, float]:


        if len(self.graph) == 0:
            return {}

        if method == 'pagerank':
            scores = nx.pagerank(self.graph, weight='weight')
        elif method == 'degree':
            scores = dict(self.graph.degree(weight='weight'))
            max_score = max(scores.values()) if scores else 1
            scores = {k: v/max_score for k, v in scores.items()}
        elif method == 'betweenness':
            scores = nx.betweenness_centrality(self.graph, weight='weight')
        elif method == 'closeness':
            scores = nx.closeness_centrality(self.graph, distance='weight')
        else:
            raise ValueError(f"Unknown method: {method}")


        for entity_id, score in scores.items():
            if entity_id in self.entity_index:
                self.entity_index[entity_id].importance = score
                self.graph.nodes[entity_id]['importance'] = score

        return scores

    def detect_communities(self, algorithm: str = 'louvain') -> Dict[str, int]:


        if len(self.graph) == 0:
            return {}


        undirected_graph = self.graph.to_undirected()

        if algorithm == 'louvain':
            try:
                import community
                communities = community.best_partition(undirected_graph, weight='weight')
            except ImportError:

                communities = nx.community.label_propagation_communities(undirected_graph)
                communities = {node: i for i, comm in enumerate(communities) for node in comm}
        elif algorithm == 'girvan_newman':
            from networkx.algorithms.community import girvan_newman
            communities_generator = girvan_newman(undirected_graph)
            communities = next(communities_generator)
            communities = {node: i for i, comm in enumerate(communities) for node in comm}
        elif algorithm == 'label_propagation':
            communities = nx.community.label_propagation_communities(undirected_graph)
            communities = {node: i for i, comm in enumerate(communities) for node in comm}
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        self.communities = communities
        return communities

    def summarize_community(self, community_id: int) -> Dict[str, Any]:

        if not self.communities:
            self.detect_communities()


        members = [node for node, comm in self.communities.items() if comm == community_id]

        if not members:
            return {}


        type_counts = {}
        for member in members:
            if member in self.graph:
                entity_type = self.graph.nodes[member].get('type', 'unknown')
                type_counts[entity_type] = type_counts.get(entity_type, 0) + 1


        subgraph = self.graph.subgraph(members)
        if len(subgraph) > 0:
            centrality = nx.degree_centrality(subgraph)
            central_node = max(centrality, key=centrality.get)
        else:
            central_node = members[0] if members else None

        summary = {
            'community_id': community_id,
            'size': len(members),
            'members': members[:10],
            'type_distribution': type_counts,
            'central_entity': central_node,
            'density': nx.density(subgraph) if len(subgraph) > 1 else 0
        }

        self.community_summaries[community_id] = summary
        return summary

    def extract_triplets(self, entity_ids: List[str] = None) -> List[Tuple[str, str, str]]:


        triplets = []

        if entity_ids:

            for entity_id in entity_ids:
                if entity_id not in self.graph:
                    continue


                for target in self.graph.successors(entity_id):
                    edge_data = self.graph[entity_id][target]
                    triplets.append((entity_id, edge_data.get('type', 'relates_to'), target))


                for source in self.graph.predecessors(entity_id):
                    edge_data = self.graph[source][entity_id]
                    triplets.append((source, edge_data.get('type', 'relates_to'), entity_id))
        else:

            for source, target, data in self.graph.edges(data=True):
                triplets.append((source, data.get('type', 'relates_to'), target))

        return list(set(triplets))

    def merge_entities(self, entity_id1: str, entity_id2: str, new_id: str = None) -> str:


        if entity_id1 not in self.graph or entity_id2 not in self.graph:
            raise ValueError("One or both entities not found")

        if new_id is None:
            new_id = entity_id1


        if new_id not in [entity_id1, entity_id2]:

            props1 = self.graph.nodes[entity_id1]
            props2 = self.graph.nodes[entity_id2]
            merged_props = {**props1, **props2}


            self.graph.add_node(new_id, **merged_props)


            if entity_id1 in self.entity_index:
                self.entity_index[new_id] = self.entity_index[entity_id1]
                self.entity_index[new_id].id = new_id


        entities_to_remove = [entity_id1, entity_id2] if new_id not in [entity_id1, entity_id2] else [entity_id2]

        for old_id in entities_to_remove:
            if old_id == new_id:
                continue


            for target in list(self.graph.successors(old_id)):
                if target != new_id:
                    edge_data = self.graph[old_id][target]
                    self.graph.add_edge(new_id, target, **edge_data)


            for source in list(self.graph.predecessors(old_id)):
                if source != new_id:
                    edge_data = self.graph[source][old_id]
                    self.graph.add_edge(source, new_id, **edge_data)


            self.graph.remove_node(old_id)
            if old_id in self.entity_index:
                del self.entity_index[old_id]

        return new_id

    def prune_graph(self, min_degree: int = 1, min_importance: float = 0.1):


        nodes_to_remove = []

        for node in self.graph.nodes():

            if node in self.mention_index:
                continue

            degree = self.graph.degree(node)
            importance = self.graph.nodes[node].get('importance', 0)

            if degree < min_degree or importance < min_importance:
                nodes_to_remove.append(node)

        for node in nodes_to_remove:

            for mid in self.concept_mentions.pop(node, []):

                mention = self.mention_index.pop(mid, None)
                if mention and mention.session_id in self.session_mentions:
                    try:
                        self.session_mentions[mention.session_id].remove(mid)
                    except ValueError:
                        pass
                if mid in self.graph:
                    self.graph.remove_node(mid)

            self.graph.remove_node(node)
            self.entity_index.pop(node, None)

        return len(nodes_to_remove)

    # Unlearning support methods
    def get_nodes_by_source(self, qa_id: str) -> List[Entity]:


        entities = []
        for entity in self.entity_index.values():
            if qa_id in entity.source_qa_ids:
                entities.append(entity)
        return entities

    def get_edges_by_source(self, qa_id: str) -> List[Relation]:


        relations = []
        for relation in self.relation_index.values():
            if qa_id in relation.source_qa_ids:
                relations.append(relation)
        return relations

    def mark_as_deleted(self, entity_ids: List[str] = None, relation_keys: List = None):


        marked_count = 0


        if entity_ids:
            for entity_id in entity_ids:
                if entity_id in self.entity_index:
                    self.entity_index[entity_id].deleted = True
                    if entity_id in self.graph.nodes:
                        self.graph.nodes[entity_id]['deleted'] = True
                    marked_count += 1


                    for mid in self.concept_mentions.get(entity_id, []):
                        if mid in self.mention_index:
                            if mid in self.graph.nodes:
                                self.graph.nodes[mid]['deleted'] = True
                            marked_count += 1


        if relation_keys:
            for rel_key in relation_keys:

                if isinstance(rel_key, str):


                    for (source, target, rel_type), relation in self.relation_index.items():


                        if relation.properties.get('id') == rel_key:
                            relation.deleted = True
                            if self.graph.has_edge(source, target):
                                self.graph[source][target]['deleted'] = True
                            marked_count += 1
                            break

                        parsed = parse_rel_key(rel_key)
                        if parsed and parsed == (source, rel_type, target):
                            relation.deleted = True
                            if self.graph.has_edge(source, target):
                                self.graph[source][target]['deleted'] = True
                            marked_count += 1
                            break

                elif isinstance(rel_key, tuple) and len(rel_key) == 3:
                    if rel_key in self.relation_index:
                        self.relation_index[rel_key].deleted = True

                        source_id, target_id, _ = rel_key
                        if self.graph.has_edge(source_id, target_id):
                            self.graph[source_id][target_id]['deleted'] = True
                        marked_count += 1

        return marked_count

    def _atomic_pickle_dump(self, path: str, obj: Any, *, make_backup: bool = True):


        dir_path = os.path.dirname(path) or "."
        os.makedirs(dir_path, exist_ok=True)

        tmp_path = path + ".tmp"
        bak_path = path + ".bak"

        with open(tmp_path, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())


        if make_backup and os.path.exists(path):
            try:
                os.replace(path, bak_path)
            except OSError:

                pass


        try:
            os.replace(tmp_path, path)
        except Exception:

            if make_backup and (not os.path.exists(path)) and os.path.exists(bak_path):
                try:
                    os.replace(bak_path, path)
                except OSError:
                    pass
            raise

    def _safe_pickle_load(self, path: str):

        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None

    def _rebuild_indices_from_graph(self):


        self.entity_index = {}
        self.relation_index = {}
        self.type_index = {}
        self.communities = None
        self.community_summaries = {}
        self.mention_index = {}
        self.concept_mentions = {}
        self.session_mentions = {}


        for node_id, node_data in self.graph.nodes(data=True):
            node_type = node_data.get("type", "unknown")


            if node_type == "mention":
                ts = node_data.get("timestamp")
                try:
                    ts_dt = datetime.fromisoformat(ts) if ts else datetime.now()
                except Exception:
                    ts_dt = datetime.now()

                mention = Mention(
                    id=node_id,
                    concept_id=node_data.get("concept_id", ""),
                    session_id=node_data.get("session_id", ""),
                    turn_id=node_data.get("turn_id"),
                    timestamp=ts_dt,
                    source=node_data.get("source", "query"),
                    context=node_data.get("context", ""),
                    confidence=node_data.get("confidence", 1.0),
                    metadata=node_data.get("metadata") or {},
                )
                self.mention_index[node_id] = mention
                self.concept_mentions.setdefault(mention.concept_id, []).append(node_id)
                self.session_mentions.setdefault(mention.session_id, []).append(node_id)
                continue


            created_at = node_data.get("created_at")
            updated_at = node_data.get("updated_at")
            try:
                created_dt = datetime.fromisoformat(created_at) if created_at else datetime.now()
            except Exception:
                created_dt = datetime.now()
            try:
                updated_dt = datetime.fromisoformat(updated_at) if updated_at else datetime.now()
            except Exception:
                updated_dt = datetime.now()

            entity = Entity(
                id=node_id,
                name=node_data.get("name", node_id),
                entity_type=node_type,
                properties=node_data.get("properties") or {},
                created_at=created_dt,
                updated_at=updated_dt,
                importance=node_data.get("importance", 0.5),
            )
            entity.deleted = bool(node_data.get("deleted", False))

            self.entity_index[node_id] = entity
            self.type_index.setdefault(entity.entity_type, set()).add(node_id)


        for source, target, edge_data in self.graph.edges(data=True):
            rel_type = edge_data.get("type", "relates_to")
            created_at = edge_data.get("created_at")
            try:
                created_dt = datetime.fromisoformat(created_at) if created_at else datetime.now()
            except Exception:
                created_dt = datetime.now()

            relation = Relation(
                source_id=source,
                target_id=target,
                relation_type=rel_type,
                properties=edge_data.get("properties") or {},
                weight=edge_data.get("weight", 1.0),
                created_at=created_dt,
            )
            relation.deleted = bool(edge_data.get("deleted", False))

            self.relation_index[(source, target, rel_type)] = relation

    def save_graph(self):


        if self.readonly:
            print(f"[KG] Skipping save_graph() in readonly mode")
            return

        if self.graph_path:

            self._atomic_pickle_dump(self.graph_path, self.graph, make_backup=True)


            index_path = self.graph_path.replace(".pkl", "_index.pkl")
            self._atomic_pickle_dump(
                index_path,
                {
                    "entity_index": self.entity_index,
                    "relation_index": self.relation_index,
                    "type_index": self.type_index,
                    "communities": self.communities,
                    "community_summaries": self.community_summaries,
                    "mention_index": self.mention_index,
                    "concept_mentions": self.concept_mentions,
                    "session_mentions": self.session_mentions,
                },
                make_backup=True,
            )

    def load_graph(self):

        if not self.graph_path:
            return

        if not os.path.exists(self.graph_path) and not os.path.exists(self.graph_path + ".bak"):
            return

        graph_obj = None
        loaded_from_backup = False

        if os.path.exists(self.graph_path):
            graph_obj = self._safe_pickle_load(self.graph_path)

        if graph_obj is None and os.path.exists(self.graph_path + ".bak"):
            print(f"[KG WARNING] Main graph file corrupted, recovering from backup: {self.graph_path}.bak")
            graph_obj = self._safe_pickle_load(self.graph_path + ".bak")
            loaded_from_backup = True

        if graph_obj is None:

            print(f"[KG ERROR] Both main and backup graph files are corrupted: {self.graph_path}")
            return

        self.graph = graph_obj
        if loaded_from_backup:
            print(f"[KG] Successfully recovered graph from backup")


        index_path = self.graph_path.replace(".pkl", "_index.pkl")
        indices = None
        index_from_backup = False

        if os.path.exists(index_path):
            indices = self._safe_pickle_load(index_path)

        if indices is None and os.path.exists(index_path + ".bak"):
            print(f"[KG WARNING] Index file corrupted, recovering from backup: {index_path}.bak")
            indices = self._safe_pickle_load(index_path + ".bak")
            index_from_backup = True

        if isinstance(indices, dict):
            self.entity_index = indices.get("entity_index", {}) or {}
            self.relation_index = indices.get("relation_index", {}) or {}
            self.type_index = indices.get("type_index", {}) or {}
            self.communities = indices.get("communities")
            self.community_summaries = indices.get("community_summaries", {}) or {}
            self.mention_index = indices.get("mention_index", {}) or {}
            self.concept_mentions = indices.get("concept_mentions", {}) or {}
            self.session_mentions = indices.get("session_mentions", {}) or {}
            if index_from_backup:
                print(f"[KG] Successfully recovered index from backup")
        else:
            print(f"[KG WARNING] Index files corrupted or missing, rebuilding from graph...")
            self._rebuild_indices_from_graph()
            print(f"[KG] Index rebuilt: {len(self.entity_index)} entities, {len(self.relation_index)} relations")


        self._migrate_relation_ids()

    def _migrate_relation_ids(self):


        migrated_count = 0

        for (source, target, rel_type), relation in self.relation_index.items():

            if 'id' not in relation.properties:

                relation.properties['id'] = to_rel_key(source, rel_type, target)
                migrated_count += 1

        if migrated_count > 0:
            print(f"[KG Migration] Backfilled {migrated_count} relation IDs with standardized keys")

            if self.graph_path and not self.readonly:
                self.save_graph()
            elif self.readonly:
                print(f"[KG Migration] Skipping save in readonly mode (migration applied in memory only)")

    def export_to_json(self, path: str = None, include_deleted: bool = False) -> Dict:

        data = {
            'nodes': [],
            'mentions': [],
            'edges': [],
            'metadata': {
                'node_count': self.graph.number_of_nodes(),
                'concept_count': len(self.entity_index),
                'mention_count': len(self.mention_index),
                'edge_count': self.graph.number_of_edges(),
                'entity_types': list(self.type_index.keys())
            }
        }


        for node_id, node_data in self.graph.nodes(data=True):
            if not include_deleted and node_data.get('deleted'):
                continue

            if node_id in self.mention_index:
                data['mentions'].append({
                    'id': node_id,
                    'concept_id': node_data.get('concept_id', ''),
                    'session_id': node_data.get('session_id', ''),
                    'source': node_data.get('source', ''),
                    'confidence': node_data.get('confidence', 1.0)
                })
                continue
            data['nodes'].append({
                'id': node_id,
                'label': node_data.get('name', node_id),
                'type': node_data.get('type', 'unknown'),
                'importance': node_data.get('importance', 0),
                'properties': node_data.get('properties', {})
            })


        for source, target, edge_data in self.graph.edges(data=True):

            if not include_deleted and edge_data.get('deleted'):
                continue
            data['edges'].append({
                'source': source,
                'target': target,
                'type': edge_data.get('type', 'relates_to'),
                'weight': edge_data.get('weight', 1.0),
                'properties': edge_data.get('properties', {})
            })

        if path:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

        return data

    def get_statistics(self) -> Dict[str, Any]:

        concept_nodes = [n for n in self.graph.nodes() if n not in self.mention_index]
        mention_nodes = list(self.mention_index.keys())
        stats = {
            'node_count': self.graph.number_of_nodes(),
            'concept_count': len(concept_nodes),
            'mention_count': len(mention_nodes),
            'edge_count': self.graph.number_of_edges(),
            'density': nx.density(self.graph) if len(self.graph) > 1 else 0,
            'is_connected': nx.is_weakly_connected(self.graph) if len(self.graph) > 0 else True,
            'entity_types': {t: len(ids) for t, ids in self.type_index.items()},
            'avg_degree': sum(dict(self.graph.degree()).values()) / len(self.graph) if len(self.graph) > 0 else 0
        }

        if len(self.graph) > 0:

            stats['diameter'] = nx.diameter(self.graph.to_undirected()) if nx.is_connected(self.graph.to_undirected()) else -1
            stats['avg_clustering'] = nx.average_clustering(self.graph.to_undirected())


            degrees = list(dict(self.graph.degree()).values())
            stats['degree_distribution'] = {
                'min': min(degrees),
                'max': max(degrees),
                'mean': np.mean(degrees),
                'std': np.std(degrees)
            }

        return stats

    def extract_relations_from_text(self, text: str, source_entities: List[str] = None) -> List[Tuple[str, str, str]]:


        if source_entities is None:
            source_entities = list(self.entity_index.keys())


        name_to_id = {}
        for eid in source_entities:
            if eid in self.entity_index:
                name = self.entity_index[eid].name.lower()
                name_to_id[name] = eid
            elif eid in self.graph:
                name = self.graph.nodes[eid].get('name', eid).lower()
                name_to_id[name] = eid

        entity_names = list(name_to_id.keys())


        if self.llm_client and entity_names:
            try:
                return self._llm_extract_relations(text, entity_names, name_to_id)
            except Exception as e:
                print(f"[KG] Model relation extraction failed. Using rules: {e}")


        return self._rule_extract_relations(text, name_to_id)

    def _llm_extract_relations(
        self, text: str, entity_names: List[str], name_to_id: Dict[str, str]
    ) -> List[Tuple[str, str, str]]:


        if len(text) > 3000:
            text = text[:3000]


        names_str = ", ".join(entity_names[:200])

        prompt = f"""Extract medical relations from the text below.

Known entities: [{names_str}]

Rules:
1. Only use entities from the known list above (match by name, case-insensitive).
2. Each relation is a triple: (source, relation_type, target).
3. Use these relation types: causes, caused_by, treats, treated_by, has_symptom, symptom_of, diagnoses, diagnosed_by, located_in, associated_with, contraindicated_with, risk_factor_for, prevents, complication_of, subtype_of.
4. Output ONLY a JSON array of triples, no explanation.

Text:
{text}

Output format: [["entity1", "relation_type", "entity2"], ...]
If no relations found, output: []"""

        response = self.llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=1024
        )

        raw = response.choices[0].message.content.strip()

        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        triples = json.loads(raw)

        relations = []
        for triple in triples:
            if len(triple) != 3:
                continue
            src, rel, tgt = triple[0].lower(), triple[1], triple[2].lower()
            src_id = name_to_id.get(src)
            tgt_id = name_to_id.get(tgt)
            if src_id and tgt_id and src_id != tgt_id:
                relations.append((src_id, rel, tgt_id))
        return relations

    def _rule_extract_relations(
        self, text: str, name_to_id: Dict[str, str]
    ) -> List[Tuple[str, str, str]]:

        relations = []
        text_lower = text.lower()

        relation_patterns = [
            (r'(\w+)\s+(?:causes?|leads? to|results? in)\s+(\w+)', 'causes'),
            (r'(\w+)\s+(?:due to|caused by|resulting from)\s+(\w+)', 'caused_by'),
            (r'(\w+)\s+(?:treats?|cures?|manages?)\s+(\w+)', 'treats'),
            (r'(\w+)\s+(?:treated with|managed with)\s+(\w+)', 'treated_by'),
            (r'(\w+)\s+(?:presents? with|shows?|exhibits?)\s+(\w+)', 'has_symptom'),
            (r'(\w+)\s+(?:is a symptom of|indicates?)\s+(\w+)', 'symptom_of'),
            (r'(\w+)\s+(?:located in|found in|occurs? in)\s+(\w+)', 'located_in'),
            (r'(\w+)\s+(?:associated with|related to|linked to)\s+(\w+)', 'associated_with'),
        ]

        for pattern, relation_type in relation_patterns:
            for match in re.finditer(pattern, text_lower):
                src = match.group(1).strip()
                tgt = match.group(2).strip()
                src_id = name_to_id.get(src)
                tgt_id = name_to_id.get(tgt)
                if src_id and tgt_id and src_id != tgt_id:
                    relations.append((src_id, relation_type, tgt_id))

        return relations

    def add_relations_from_text(self, text: str, source_qa_id: str = None) -> int:


        relations = self.extract_relations_from_text(text)
        added_count = 0

        for source_id, relation_type, target_id in relations:

            if not self.graph.has_edge(source_id, target_id):
                try:
                    relation = Relation(
                        source_id=source_id,
                        target_id=target_id,
                        relation_type=relation_type,
                        weight=0.8,
                        properties={'auto_extracted': True}
                    )
                    if source_qa_id:
                        relation.source_qa_ids.add(source_qa_id)

                    self.add_relation(relation)
                    added_count += 1
                except ValueError:

                    continue

        return added_count

    def llm_enrich_graph(self, text: str, source_qa_id: str = None) -> Tuple[int, int]:


        if not self.llm_client:
            return 0, 0

        if len(text) > 3000:
            text = text[:3000]

        prompt = f"""Extract medical entities and their relations from the text below.

Rules:
1. Entities must be specific medical concepts (diseases, symptoms, drugs, procedures, anatomy, lab tests, etc.)
2. Do NOT extract generic words like "patient", "question", "figure", "following".
3. Entity names should be normalized lowercase (e.g. "urinary tract infection", "nitrofurantoin").
4. Relations: causes, treats, has_symptom, diagnosed_by, located_in, associated_with, risk_factor_for, contraindicated_with, prevents, complication_of, subtype_of.
5. Output JSON with two keys: "entities" and "relations".

Text:
{text}

Output format:
{{"entities": ["entity1", "entity2", ...], "relations": [["entity1", "relation_type", "entity2"], ...]}}
If nothing found, output: {{"entities": [], "relations": []}}"""

        try:
            response = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=1024
            )
            raw = response.choices[0].message.content.strip()
            if "```" in raw:
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            data = json.loads(raw)
        except Exception as e:
            print(f"[KG] Model call failed during graph enrichment: {e}")
            return 0, 0


        new_entities = 0
        entities = data.get("entities", [])
        for name in entities:
            name = name.strip().lower()
            if not name or len(name) < 2:
                continue
            eid = f"concept_{name.replace(' ', '_')}"
            if eid not in self.graph:
                entity = Entity(
                    id=eid, name=name, entity_type="concept",
                    properties={"llm_extracted": True}
                )
                self.add_entity(entity)
                new_entities += 1


        new_relations = 0
        for triple in data.get("relations", []):
            if len(triple) != 3:
                continue
            src_name = triple[0].strip().lower()
            rel_type = triple[1].strip()
            tgt_name = triple[2].strip().lower()
            src_id = f"concept_{src_name.replace(' ', '_')}"
            tgt_id = f"concept_{tgt_name.replace(' ', '_')}"

            if src_id not in self.graph or tgt_id not in self.graph:
                continue
            if src_id == tgt_id:
                continue
            if self.graph.has_edge(src_id, tgt_id):
                continue

            relation = Relation(
                source_id=src_id, target_id=tgt_id,
                relation_type=rel_type, weight=0.85,
                properties={"llm_extracted": True}
            )
            if source_qa_id:
                relation.source_qa_ids.add(source_qa_id)
            try:
                self.add_relation(relation)
                new_relations += 1
            except ValueError:
                continue

        return new_entities, new_relations

    def add_similarity_edges(self, similarity_threshold: float = 0.7, max_edges_per_node: int = 5) -> int:


        from difflib import SequenceMatcher

        def text_similarity(a: str, b: str) -> float:

            return SequenceMatcher(None, a.lower(), b.lower()).ratio()

        added_count = 0
        nodes = list(self.graph.nodes())


        isolated_nodes = [n for n in nodes if self.graph.degree(n) == 0]

        print(f"   Found {len(isolated_nodes)} isolated nodes")

        for node_id in isolated_nodes:
            node_data = self.graph.nodes[node_id]
            node_name = node_data.get('name', node_id)
            node_type = node_data.get('type', 'unknown')


            similar_nodes = []

            for other_id in nodes:
                if other_id == node_id:
                    continue

                other_data = self.graph.nodes[other_id]
                other_name = other_data.get('name', other_id)
                other_type = other_data.get('type', 'unknown')


                if node_type != other_type:
                    continue


                similarity = text_similarity(node_name, other_name)

                if similarity >= similarity_threshold:
                    similar_nodes.append((other_id, similarity))


            similar_nodes.sort(key=lambda x: x[1], reverse=True)
            similar_nodes = similar_nodes[:max_edges_per_node]


            for other_id, similarity in similar_nodes:
                if not self.graph.has_edge(node_id, other_id):
                    try:
                        relation = Relation(
                            source_id=node_id,
                            target_id=other_id,
                            relation_type='similar_to',
                            weight=similarity,
                            properties={'similarity_score': similarity, 'auto_generated': True}
                        )
                        self.add_relation(relation)
                        added_count += 1
                    except ValueError:
                        continue

        return added_count

    def add_cross_session_links(self, memories: Dict[str, Any]) -> int:


        added_count = 0


        session_entities = {}  # {session_id: [entity_ids]}

        for node_id in self.graph.nodes():
            node_data = self.graph.nodes[node_id]

            session_id = node_data.get('properties', {}).get('session_id')

            if session_id:
                if session_id not in session_entities:
                    session_entities[session_id] = []
                session_entities[session_id].append(node_id)

        print(f"   Found {len(session_entities)} sessions")


        for node_id in self.graph.nodes():
            node_data = self.graph.nodes[node_id]
            node_name = node_data.get('name', '').lower()
            node_type = node_data.get('type', 'unknown')
            current_session = node_data.get('properties', {}).get('session_id')

            if not node_name or not current_session:
                continue


            for other_id in self.graph.nodes():
                if other_id == node_id:
                    continue

                other_data = self.graph.nodes[other_id]
                other_name = other_data.get('name', '').lower()
                other_type = other_data.get('type', 'unknown')
                other_session = other_data.get('properties', {}).get('session_id')


                if (other_session and other_session != current_session and
                    node_name == other_name and node_type == other_type):


                    if not self.graph.has_edge(node_id, other_id):
                        try:
                            relation = Relation(
                                source_id=node_id,
                                target_id=other_id,
                                relation_type='cross_session_same_concept',
                                weight=1.0,
                                properties={
                                    'from_session': current_session,
                                    'to_session': other_session,
                                    'auto_generated': True
                                }
                            )
                            self.add_relation(relation)
                            added_count += 1
                        except ValueError:
                            continue

        return added_count


@dataclass
class MedicalTriplet:

    subject: str
    object: str
    relation: str
    confidence: float = 1.0
    source: str = "dialogue"
    temporal: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)

    def to_string(self) -> str:

        return f"{self.subject}, {self.relation}, {self.object}"

    def to_dict(self) -> Dict[str, Any]:

        return {
            'subject': self.subject,
            'object': self.object,
            'relation': self.relation,
            'confidence': self.confidence,
            'source': self.source,
            'temporal': self.temporal,
            'metadata': self.metadata,
            'created_at': self.created_at.isoformat()
        }


class MedicalAriGraph:


    def __init__(self, model_name: str = "gpt-4o-mini", llm_client=None, storage_dir: str = str(OUTPUT / "medical_arigraph")):
        self.model_name = model_name


        if llm_client is None:

            api_key = os.environ.get("OPENAI_API_KEY")
            base_url = os.environ.get("OPENAI_BASE_URL")

            self.client = openai.OpenAI(
                api_key=api_key,
                base_url=base_url
            )
        else:
            self.client = llm_client

        self.storage_dir = storage_dir
        os.makedirs(storage_dir, exist_ok=True)


        self.medical_triplets: List[MedicalTriplet] = []
        self.triplet_index: Dict[str, List[int]] = {}


        self.episodic_cases: Dict[str, Dict[str, Any]] = {}


        self.medical_entity_types = {
            'patient_characteristics': ['age', 'gender', 'pregnancy', 'occupation'],
            'symptoms': ['chest_pain', 'fever', 'headache', 'fatigue', 'nausea'],
            'diseases': ['diabetes', 'hypertension', 'cancer', 'infection'],
            'medications': ['aspirin', 'insulin', 'antibiotics', 'analgesics'],
            'anatomy': ['heart', 'liver', 'lung', 'brain', 'kidney'],
            'procedures': ['surgery', 'biopsy', 'imaging', 'blood_test'],
            'lab_values': ['glucose', 'blood_pressure', 'temperature', 'heart_rate']
        }


        self.medical_relations = {

            'presents_with': 'patient presents with symptoms',
            'diagnosed_with': 'diagnosed with disease',
            'treated_with': 'treated with medication',
            'caused_by': 'caused by',
            'symptom_of': 'symptom of',
            'contraindicated_in': 'contraindicated in',
            'safe_in': 'safe for use in',


            'located_in': 'located in',
            'affects': 'affects body site',


            'treats': 'treats',
            'prevents': 'prevents',
            'side_effect_of': 'side effect of',


            'age_group': 'age group',
            'gender_specific': 'specific to gender',
            'pregnancy_category': 'pregnancy category'
        }

        self.load_graph()

    def extract_medical_triplets_from_qa(self, qa_case: Dict[str, Any]) -> List[MedicalTriplet]:


        question = qa_case.get('question', '')

        correct_answer = qa_case.get('correct_answer', qa_case.get('answer', ''))
        options = qa_case.get('options', {})


        medical_prompt = f"""
You are a medical knowledge extraction expert. Extract medical triplets from this clinical case.

**Clinical Case:**
{question}

**Correct Answer:** {correct_answer}

**Options:** {options}

Extract medical relationships in the format: subject, relation, object

Focus on extracting:
1. Patient characteristics (age, gender, pregnancy status)
2. Symptoms and signs
3. Diseases and conditions
4. Medications and treatments
5. Anatomical locations
6. Lab values and vital signs

Medical relation types to use:
- presents_with (patient presents with symptom)
- diagnosed_with (patient diagnosed with disease)
- treated_with (condition treated with medication)
- located_in (symptom/disease located in anatomy)
- contraindicated_in (medication contraindicated in condition)
- safe_in (medication safe in condition)
- symptom_of (symptom is symptom of disease)

Example format:
23-year-old female, presents_with, burning urination
burning urination, symptom_of, UTI
pregnancy, contraindicated_in, tetracycline
nitrofurantoin, safe_in, pregnancy
UTI, treated_with, nitrofurantoin

Extract 5-10 relevant medical triplets:
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a medical knowledge extraction expert."},
                    {"role": "user", "content": medical_prompt}
                ],
                temperature=0.1
            )

            triplets_text = response.choices[0].message.content
            triplets = self._parse_triplets_from_text(triplets_text)

            return triplets

        except Exception as e:
            print(f"[Medical AriGraph] Triplet extraction failed: {e}")
            return self._fallback_triplet_extraction(qa_case)

    def _parse_triplets_from_text(self, text: str) -> List[MedicalTriplet]:

        triplets = []
        lines = text.strip().split('\n')

        for line in lines:
            line = line.strip()
            if not line or not ',' in line:
                continue


            line = re.sub(r'^\d+\.\s*', '', line)

            parts = [part.strip() for part in line.split(',')]
            if len(parts) >= 3:
                subject = parts[0].strip(' "\'-')
                relation = parts[1].strip(' "\'-')
                object = parts[2].strip(' "\'-')

                if subject and relation and object:
                    triplet = MedicalTriplet(
                        subject=subject.lower(),
                        object=object.lower(),
                        relation=relation.lower(),
                        source="medqa_extraction",
                        confidence=0.8
                    )
                    triplets.append(triplet)

        return triplets

    def _fallback_triplet_extraction(self, qa_case: Dict[str, Any]) -> List[MedicalTriplet]:

        triplets = []
        question = qa_case.get('question', '').lower()
        answer = qa_case.get('answer', '').lower()


        if 'pregnant' in question or 'pregnancy' in question:
            triplets.append(MedicalTriplet(
                subject="patient",
                object="pregnancy",
                relation="has_condition",
                source="fallback"
            ))

        if 'pain' in question:
            pain_location = self._extract_pain_location(question)
            if pain_location:
                triplets.append(MedicalTriplet(
                    subject="patient",
                    object=f"{pain_location}_pain",
                    relation="presents_with",
                    source="fallback"
                ))

        return triplets

    def _extract_pain_location(self, text: str) -> Optional[str]:

        pain_locations = {
            'chest': 'chest', 'head': 'head', 'abdominal': 'abdomen',
            'back': 'back', 'leg': 'leg', 'arm': 'arm'
        }

        for location in pain_locations:
            if location in text:
                return pain_locations[location]
        return None

    def add_triplets(self, triplets: List[MedicalTriplet]):

        for triplet in triplets:

            if not self._triplet_exists(triplet):
                idx = len(self.medical_triplets)
                self.medical_triplets.append(triplet)


                self._update_triplet_index(triplet.subject, idx)
                self._update_triplet_index(triplet.object, idx)

    def _triplet_exists(self, triplet: MedicalTriplet) -> bool:

        triplet_str = triplet.to_string()
        return any(existing.to_string() == triplet_str for existing in self.medical_triplets)

    def _update_triplet_index(self, entity: str, triplet_idx: int):

        if entity not in self.triplet_index:
            self.triplet_index[entity] = []
        self.triplet_index[entity].append(triplet_idx)

    def get_associated_triplets(self, entities: List[str], max_depth: int = 2) -> List[str]:


        associated = set()
        current_entities = set(entity.lower() for entity in entities)

        for depth in range(max_depth):
            next_entities = set()

            for entity in current_entities:
                if entity in self.triplet_index:
                    for triplet_idx in self.triplet_index[entity]:
                        triplet = self.medical_triplets[triplet_idx]
                        associated.add(triplet.to_string())


                        if triplet.subject == entity:
                            next_entities.add(triplet.object)
                        if triplet.object == entity:
                            next_entities.add(triplet.subject)

            current_entities = next_entities

        return list(associated)

    def add_episodic_memory(self, qa_case: Dict[str, Any], extracted_triplets: List[MedicalTriplet], abstraction_summary: str = None):


        case_id = hashlib.md5(str(qa_case).encode()).hexdigest()[:16]


        episodic_memory = {
            'qa_case': qa_case,
            'triplets': [t.to_dict() for t in extracted_triplets],
            'abstraction_summary': abstraction_summary,
            'domain': qa_case.get('meta_info', 'general'),
            'timestamp': datetime.now().isoformat(),
            'case_id': case_id,
            'entities': list(set([t.subject for t in extracted_triplets] + [t.object for t in extracted_triplets]))
        }

        self.episodic_cases[case_id] = episodic_memory

    def _extract_case_keywords(self, qa_case: Dict[str, Any]) -> List[str]:


        keywords = []
        question = qa_case.get('question', '').lower()
        answer = qa_case.get('answer', '').lower()


        for entity_type, entity_list in self.medical_entity_types.items():
            for entity in entity_list:
                if entity in question or entity in answer:
                    keywords.append(entity)


        age_match = re.search(r'(\d+)-year-old', question)
        if age_match:
            keywords.append(f"age_{age_match.group(1)}")

        return list(set(keywords))

    def search_similar_cases(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:


        query_lower = query.lower()
        scored_cases = []

        for case_id, memory in self.episodic_cases.items():
            score = self._calculate_case_similarity(query_lower, memory)
            if score > 0:
                scored_cases.append((score, memory))


        scored_cases.sort(key=lambda x: x[0], reverse=True)
        return [case for score, case in scored_cases[:top_k]]

    def _calculate_case_similarity(self, query: str, memory: Dict[str, Any]) -> float:


        score = 0.0
        query_lower = query.lower()


        entities = memory.get('entities', [])
        entity_matches = sum(1 for entity in entities if entity in query_lower)
        entity_score = entity_matches / len(entities) if entities else 0


        abstraction_summary = memory.get('abstraction_summary', '')
        if abstraction_summary:
            summary_words = set(abstraction_summary.lower().split())
            query_words = set(query_lower.split())
            summary_overlap = len(query_words & summary_words) / len(query_words) if query_words else 0
        else:
            summary_overlap = 0


        qa_case = memory['qa_case']
        question_text = qa_case.get('question', '').lower()
        question_words = set(question_text.split())
        query_words = set(query_lower.split())
        text_overlap = len(query_words & question_words) / len(query_words) if query_words else 0


        score = entity_score * 0.4 + summary_overlap * 0.4 + text_overlap * 0.2
        return score

    def hybrid_medical_search(self, query: str, top_k: int = 5) -> Dict[str, List]:


        results = {
            'triplets': [],
            'similar_cases': [],
            'entities': []
        }


        query_entities = self._extract_entities_from_query(query)
        results['entities'] = query_entities


        if query_entities:
            associated_triplets = self.get_associated_triplets(query_entities, max_depth=2)
            results['triplets'] = associated_triplets[:top_k]


        similar_cases = self.search_similar_cases(query, top_k=3)
        results['similar_cases'] = similar_cases

        return results

    def _extract_entities_from_query(self, query: str) -> List[str]:

        entities = []
        query_lower = query.lower()


        for entity_type, entity_list in self.medical_entity_types.items():
            for entity in entity_list:
                if entity in query_lower:
                    entities.append(entity)


        age_match = re.search(r'(\d+)[-\s]year[-\s]old', query_lower)
        if age_match:
            entities.append(f"{age_match.group(1)}_years_old")

        return entities

    def get_statistics(self) -> Dict[str, Any]:

        return {
            'total_triplets': len(self.medical_triplets),
            'unique_entities': len(self.triplet_index),
            'episodic_cases': len(self.episodic_cases),
            'relation_types': len(set(t.relation for t in self.medical_triplets)),
            'source_distribution': self._get_source_distribution()
        }

    def _get_source_distribution(self) -> Dict[str, int]:

        distribution = {}
        for triplet in self.medical_triplets:
            source = triplet.source
            distribution[source] = distribution.get(source, 0) + 1
        return distribution

    def save_graph(self):


        triplets_path = os.path.join(self.storage_dir, "medical_triplets.json")
        triplets_data = [t.to_dict() for t in self.medical_triplets]
        with open(triplets_path, 'w', encoding='utf-8') as f:
            json.dump(triplets_data, f, ensure_ascii=False, indent=2)


        episodic_path = os.path.join(self.storage_dir, "episodic_cases.json")
        with open(episodic_path, 'w', encoding='utf-8') as f:
            json.dump(self.episodic_cases, f, ensure_ascii=False, indent=2)


        index_path = os.path.join(self.storage_dir, "triplet_index.json")
        with open(index_path, 'w', encoding='utf-8') as f:
            json.dump(self.triplet_index, f, ensure_ascii=False, indent=2)

    def load_graph(self):

        try:

            triplets_path = os.path.join(self.storage_dir, "medical_triplets.json")
            if os.path.exists(triplets_path):
                with open(triplets_path, 'r', encoding='utf-8') as f:
                    triplets_data = json.load(f)

                self.medical_triplets = []
                for data in triplets_data:
                    triplet = MedicalTriplet(
                        subject=data['subject'],
                        object=data['object'],
                        relation=data['relation'],
                        confidence=data.get('confidence', 1.0),
                        source=data.get('source', 'unknown'),
                        temporal=data.get('temporal', False),
                        metadata=data.get('metadata', {}),
                        created_at=datetime.fromisoformat(data['created_at'])
                    )
                    self.medical_triplets.append(triplet)


            episodic_path = os.path.join(self.storage_dir, "episodic_cases.json")
            if os.path.exists(episodic_path):
                with open(episodic_path, 'r', encoding='utf-8') as f:
                    self.episodic_cases = json.load(f)


            index_path = os.path.join(self.storage_dir, "triplet_index.json")
            if os.path.exists(index_path):
                with open(index_path, 'r', encoding='utf-8') as f:
                    self.triplet_index = json.load(f)

        except Exception as e:
            print(f"[Medical AriGraph] Failed to load graph: {e}")

    def export_to_json(self, export_path: str = None) -> Dict[str, Any]:

        if not export_path:
            export_path = os.path.join(self.storage_dir, "medical_arigraph_export.json")

        export_data = {
            'metadata': {
                'creation_time': datetime.now().isoformat(),
                'total_triplets': len(self.medical_triplets),
                'total_cases': len(self.episodic_cases)
            },
            'triplets': [t.to_dict() for t in self.medical_triplets],
            'episodic_cases': self.episodic_cases,
            'statistics': self.get_statistics()
        }

        with open(export_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)

        return export_data
