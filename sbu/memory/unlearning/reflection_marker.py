import json
import os
from typing import List, Dict
from datetime import datetime


class ReflectionMarker:


    def __init__(self, memory_dir: str):


        self.memory_dir = memory_dir
        self.reflections_file = os.path.join(memory_dir, "reflections.json")
        self.reflections = []
        self._original_format = 'dict'

        self._load()

    def _load(self):

        if not os.path.exists(self.reflections_file):
            print(f"[ReflectionMarker] No reflections file found at {self.reflections_file}")
            return

        try:
            with open(self.reflections_file, 'r') as f:
                data = json.load(f)


            if isinstance(data, dict) and 'reflections' in data:
                self._original_format = 'dict'
                self.reflections = data['reflections']
            elif isinstance(data, list):
                self._original_format = 'list'
                self.reflections = data
            else:
                print(f"[ReflectionMarker] Unexpected format in {self.reflections_file}")

        except Exception as e:
            print(f"[ReflectionMarker] Failed to load reflections: {e}")

    def _save(self):

        os.makedirs(self.memory_dir, exist_ok=True)


        if self._original_format == 'list':
            data = self.reflections
        else:
            data = {"reflections": self.reflections}

        with open(self.reflections_file, 'w') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def mark_outdated(self, reflection_id: str, reason: str = "source_memory_deleted") -> bool:


        found = False

        for refl in self.reflections:

            refl_id = refl.get('id') or refl.get('reflection_id') or refl.get('memory_id')

            if refl_id == reflection_id:
                refl['outdated'] = True
                refl['outdated_reason'] = reason
                refl['outdated_at'] = datetime.now().isoformat()
                found = True
                break

        if found:
            self._save()
            return True
        else:
            print(f"[ReflectionMarker] Reflection {reflection_id} not found")
            return False

    def mark_multiple_outdated(self, reflection_ids: List[str], reason: str = "source_memory_deleted") -> Dict[str, int]:


        marked_count = 0
        not_found_count = 0

        for reflection_id in reflection_ids:
            if self.mark_outdated(reflection_id, reason):
                marked_count += 1
            else:
                not_found_count += 1

        return {
            "marked": marked_count,
            "not_found": not_found_count
        }

    def get_outdated_reflections(self) -> List[Dict]:


        return [refl for refl in self.reflections if refl.get('outdated', False)]

    def remove_outdated_reflections(self, reflection_ids: List[str] = None) -> int:


        if reflection_ids:

            original_count = len(self.reflections)
            self.reflections = [
                refl for refl in self.reflections
                if not (refl.get('outdated', False) and (refl.get('id') or refl.get('reflection_id')) in reflection_ids)
            ]
            removed = original_count - len(self.reflections)
        else:

            original_count = len(self.reflections)
            self.reflections = [refl for refl in self.reflections if not refl.get('outdated', False)]
            removed = original_count - len(self.reflections)

        if removed > 0:
            self._save()

        return removed

    def get_stats(self) -> Dict:

        total = len(self.reflections)
        outdated = len([refl for refl in self.reflections if refl.get('outdated', False)])

        return {
            'total_reflections': total,
            'outdated_reflections': outdated,
            'active_reflections': total - outdated,
            'outdated_percentage': (outdated / total * 100) if total > 0 else 0
        }
