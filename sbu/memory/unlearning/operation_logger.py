import json
import os
import time
import hashlib
from typing import List, Set, Dict, Any, Optional


class OperationLogger:
    def __init__(self, base_dir: str, ops_dir_name: str = "ops"):


        self.base_dir = base_dir
        self.ops_dir = os.path.join(base_dir, ops_dir_name)
        os.makedirs(self.ops_dir, exist_ok=True)

    @staticmethod
    def _compute_content_hash(content: str) -> str:

        return hashlib.sha256(content.encode('utf-8')).hexdigest()

    @staticmethod
    def _compute_file_hash(file_path: str) -> Optional[str]:

        if not os.path.exists(file_path):
            return None
        try:
            with open(file_path, 'rb') as f:
                return hashlib.sha256(f.read()).hexdigest()
        except Exception:
            return None

    @staticmethod
    def _compute_entry_hash(entry: Dict[str, Any]) -> str:


        entry_copy = {k: v for k, v in entry.items() if k not in ['prev_hash', 'curr_hash']}
        entry_str = json.dumps(entry_copy, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(entry_str.encode('utf-8')).hexdigest()

    def _get_last_entry_hash(self, op_id: str) -> Optional[str]:

        path = self._wal_path(op_id)
        if not os.path.exists(path):
            return None

        last_hash = None
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        entry = json.loads(line.strip())
                        if 'curr_hash' in entry:
                            last_hash = entry['curr_hash']
                    except Exception:
                        continue
        except Exception:
            pass

        return last_hash

    def _op_meta_path(self, op_id: str) -> str:
        return os.path.join(self.ops_dir, f"{op_id}.json")

    def _wal_path(self, op_id: str) -> str:
        return os.path.join(self.ops_dir, f"{op_id}_wal.log")

    def _targets_path(self, op_id: str) -> str:
        return os.path.join(self.ops_dir, f"{op_id}_targets.json")

    def create_operation(self, qa_ids: List[str], trigger_reason: str = "manual") -> str:


        ts = time.strftime("%Y%m%d_%H%M%S")
        uniq = int(time.time() * 1000) % 1000000
        op_id = f"unlearn_{ts}_{uniq:06d}"

        meta = {
            "op_id": op_id,
            "created_at": int(time.time()),
            "state": "created",  # created -> finding -> blocking -> cleanup -> completed/failed
            "qa_ids": qa_ids,
            "trigger_reason": trigger_reason,
        }

        with open(self._op_meta_path(op_id), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return op_id

    def update_state(self, op_id: str, state: str, extra: Dict[str, Any] = None) -> None:
        path = self._op_meta_path(op_id)
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["state"] = state
        meta["updated_at"] = int(time.time())
        if extra:
            meta.update(extra)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    def write_targets(self, op_id: str, manifest: Dict[str, Any]) -> None:
        with open(self._targets_path(op_id), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

    def append_wal(self, op_id: str, phase: str, batch_type: str, processed_ids: List[str],
                   batch_id: int = None, content_hashes: Dict[str, str] = None,
                   state_file_hashes: Dict[str, str] = None) -> str:


        entry = {
            "op_id": op_id,
            "phase": phase,
            "batch_type": batch_type,
            "processed": processed_ids,
            "ts": int(time.time())
        }
        if batch_id is not None:
            entry["batch_id"] = batch_id


        if content_hashes:
            entry["content_hashes"] = content_hashes


        if state_file_hashes:
            entry["state_file_hashes"] = state_file_hashes


        prev_hash = self._get_last_entry_hash(op_id)
        if prev_hash:
            entry["prev_hash"] = prev_hash


        curr_hash = self._compute_entry_hash(entry)
        entry["curr_hash"] = curr_hash

        with open(self._wal_path(op_id), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        return curr_hash

    def recover_operation(self, op_id: str) -> Set[str]:
        path = self._wal_path(op_id)
        done: Set[str] = set()
        if not os.path.exists(path):
            return done
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line.strip())
                    for pid in obj.get("processed", []):
                        done.add(pid)
                except Exception:
                    continue
        return done

    def recover_batches(self, op_id: str, phase: str = "cleanup", batch_type: str = None) -> Set[int]:


        path = self._wal_path(op_id)
        processed_batches: Set[int] = set()
        if not os.path.exists(path):
            return processed_batches

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line.strip())

                    if (obj.get("phase") == phase and
                        "batch_id" in obj and
                        (batch_type is None or obj.get("batch_type") == batch_type)):
                        processed_batches.add(obj["batch_id"])
                except Exception:
                    continue

        return processed_batches

    def archive_completed(self, keep_days: int = 7) -> int:

        archived = 0
        archive_dir = os.path.join(self.ops_dir, "archive")
        os.makedirs(archive_dir, exist_ok=True)
        now = time.time()

        for name in os.listdir(self.ops_dir):
            if not name.startswith("unlearn_") or not name.endswith(".json"):
                continue
            path = os.path.join(self.ops_dir, name)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("state") == "completed" and now - meta.get("updated_at", now) > keep_days * 86400:
                    os.replace(path, os.path.join(archive_dir, name))
                    archived += 1
            except Exception:
                continue
        return archived

    def verify_hash_chain(self, op_id: str) -> Dict[str, Any]:


        path = self._wal_path(op_id)
        if not os.path.exists(path):
            return {
                "valid": False,
                "total_entries": 0,
                "verified_entries": 0,
                "broken_chains": [],
                "invalid_hashes": [],
                "error": "WAL file not found"
            }

        result = {
            "valid": True,
            "total_entries": 0,
            "verified_entries": 0,
            "broken_chains": [],
            "invalid_hashes": []
        }

        prev_hash = None
        line_num = 0

        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line_num += 1
                    result["total_entries"] += 1

                    try:
                        entry = json.loads(line.strip())


                        if 'curr_hash' in entry:
                            computed_hash = self._compute_entry_hash(entry)
                            if computed_hash != entry['curr_hash']:
                                result["invalid_hashes"].append(line_num)
                                result["valid"] = False
                                continue


                        if prev_hash is not None:
                            if 'prev_hash' not in entry:
                                result["broken_chains"].append(line_num)
                                result["valid"] = False
                            elif entry['prev_hash'] != prev_hash:
                                result["broken_chains"].append(line_num)
                                result["valid"] = False
                            else:
                                result["verified_entries"] += 1
                        else:

                            result["verified_entries"] += 1


                        if 'curr_hash' in entry:
                            prev_hash = entry['curr_hash']

                    except json.JSONDecodeError:
                        result["invalid_hashes"].append(line_num)
                        result["valid"] = False

        except Exception as e:
            result["valid"] = False
            result["error"] = str(e)

        return result

    def verify_state_file_integrity(self, op_id: str, state_files: Dict[str, str]) -> Dict[str, Any]:


        path = self._wal_path(op_id)
        if not os.path.exists(path):
            return {
                "valid": False,
                "error": "WAL file not found"
            }

        result = {
            "valid": True,
            "checked_files": {},
            "mismatches": []
        }


        last_state_hashes = {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        entry = json.loads(line.strip())
                        if 'state_file_hashes' in entry:
                            last_state_hashes.update(entry['state_file_hashes'])
                    except Exception:
                        continue
        except Exception as e:
            return {
                "valid": False,
                "error": f"Failed to read WAL: {e}"
            }


        for file_name, file_path in state_files.items():
            current_hash = self._compute_file_hash(file_path)
            recorded_hash = last_state_hashes.get(file_name)

            result["checked_files"][file_name] = {
                "current_hash": current_hash,
                "recorded_hash": recorded_hash,
                "match": current_hash == recorded_hash if recorded_hash else None
            }

            if recorded_hash and current_hash != recorded_hash:
                result["valid"] = False
                result["mismatches"].append(file_name)

        return result
