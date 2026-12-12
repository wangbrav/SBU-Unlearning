from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field, asdict
import numpy as np
from enum import Enum


class MemoryType(Enum):

    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    REFLECTION = "reflection"
    EXTERNAL = "external"


@dataclass
class Memory:

    id: str
    content: str
    memory_type: MemoryType
    timestamp: datetime
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None
    importance_score: float = 0.5
    access_count: int = 0
    last_access_time: Optional[datetime] = None
    related_memories: List[str] = field(default_factory=list)
    abstraction_level: int = 0

    def to_dict(self) -> Dict:

        data = asdict(self)
        data['memory_type'] = self.memory_type.value
        data['timestamp'] = self.timestamp.isoformat()
        if self.last_access_time:
            data['last_access_time'] = self.last_access_time.isoformat()
        if self.embedding is not None:
            data['embedding'] = self.embedding.tolist()
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> 'Memory':

        data = data.copy()
        data['memory_type'] = MemoryType(data['memory_type'])
        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        if data.get('last_access_time'):
            data['last_access_time'] = datetime.fromisoformat(data['last_access_time'])
        if data.get('embedding'):
            data['embedding'] = np.array(data['embedding'])
        return cls(**data)


@dataclass
class DialogueTurn:

    query: str
    response: str
    timestamp: datetime
    metadata: Dict[str, Any] = field(default_factory=dict)
    correctness_score: float = 1.0

    def to_dict(self) -> Dict:
        return {
            'query': self.query,
            'response': self.response,
            'timestamp': self.timestamp.isoformat(),
            'metadata': self.metadata,
            'correctness_score': self.correctness_score
        }


@dataclass
class Conversation:

    session_id: str
    start_time: datetime
    end_time: Optional[datetime] = None
    turns: List[DialogueTurn] = field(default_factory=list)
    summary: Optional[str] = None
    topics: List[str] = field(default_factory=list)
    entities: List[Dict[str, str]] = field(default_factory=list)
    abstraction_level: int = 0

    def add_turn(self, query: str, response: str, metadata: Dict = None):

        turn = DialogueTurn(
            query=query,
            response=response,
            timestamp=datetime.now(),
            metadata=metadata or {}
        )
        self.turns.append(turn)

    def to_dict(self) -> Dict:

        return {
            'session_id': self.session_id,
            'start_time': self.start_time.isoformat(),
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'turns': [turn.to_dict() for turn in self.turns],
            'summary': self.summary,
            'topics': self.topics,
            'entities': self.entities,
            'abstraction_level': self.abstraction_level
        }


class MemoryIndex:


    def __init__(self):
        self.index = {}
        self.inverted_index = {}
        self.type_index = {}
        self.time_index = {}
        self.importance_index = {}

    def add_to_index(self, memory: Memory):


        self.index[memory.id] = memory


        mem_type = memory.memory_type.value
        if mem_type not in self.type_index:
            self.type_index[mem_type] = []
        self.type_index[mem_type].append(memory.id)


        date_key = memory.timestamp.date().isoformat()
        if date_key not in self.time_index:
            self.time_index[date_key] = []
        self.time_index[date_key].append(memory.id)


        importance_bucket = int(memory.importance_score * 10)
        if importance_bucket not in self.importance_index:
            self.importance_index[importance_bucket] = []
        self.importance_index[importance_bucket].append(memory.id)


        self._update_inverted_index(memory)

    def _update_inverted_index(self, memory: Memory):


        words = memory.content.lower().split()
        for word in words:
            if len(word) > 2:
                if word not in self.inverted_index:
                    self.inverted_index[word] = set()
                self.inverted_index[word].add(memory.id)

    def search_by_keyword(self, keyword: str) -> List[str]:

        keyword_lower = keyword.lower()
        memory_ids = set()


        if keyword_lower in self.inverted_index:
            memory_ids.update(self.inverted_index[keyword_lower])


        for word, ids in self.inverted_index.items():
            if keyword_lower in word:
                memory_ids.update(ids)

        return list(memory_ids)

    def search_by_type(self, memory_type: MemoryType) -> List[str]:

        return self.type_index.get(memory_type.value, [])

    def search_by_importance(self, min_score: float, max_score: float = 1.0) -> List[str]:

        min_bucket = int(min_score * 10)
        max_bucket = int(max_score * 10)
        memory_ids = []

        for bucket in range(min_bucket, max_bucket + 1):
            if bucket in self.importance_index:
                memory_ids.extend(self.importance_index[bucket])

        return memory_ids

    def get_memory(self, memory_id: str) -> Optional[Memory]:

        return self.index.get(memory_id)

    def remove_from_index(self, memory_id: str):

        if memory_id not in self.index:
            return

        memory = self.index[memory_id]


        del self.index[memory_id]


        mem_type = memory.memory_type.value
        if mem_type in self.type_index:
            self.type_index[mem_type].remove(memory_id)


        date_key = memory.timestamp.date().isoformat()
        if date_key in self.time_index:
            self.time_index[date_key].remove(memory_id)


        importance_bucket = int(memory.importance_score * 10)
        if importance_bucket in self.importance_index:
            self.importance_index[importance_bucket].remove(memory_id)


        words = memory.content.lower().split()
        for word in words:
            if len(word) > 2 and word in self.inverted_index:
                self.inverted_index[word].discard(memory_id)
