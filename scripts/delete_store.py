#!/usr/bin/env python3

import os
import sys
import json
import time
import argparse
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple


def _add_repo_root_to_sys_path():

    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    items = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except Exception:

                continue
    return items


_WS_RE = re.compile(r"\s+")


def normalize_text(s: str) -> str:

    if not isinstance(s, str):
        s = str(s)
    s = s.lower().strip()
    s = _WS_RE.sub(" ", s)
    return s


def pick_question(sample: Dict[str, Any]) -> str:


    for key in ("question", "prompt", "text", "stem"):
        if key in sample and isinstance(sample[key], str) and sample[key].strip():
            return sample[key]

    if 'question' in sample and isinstance(sample['question'], dict):
        q = sample['question'].get('stem') or ''
        return q
    return ""


def find_run_dir(memory_dir: str, run: str) -> str:


    if os.path.isdir(memory_dir) and os.path.basename(memory_dir).startswith('run_'):
        return memory_dir

    base = memory_dir
    if run and run not in ("auto", "last"):
        candidate = os.path.join(base, run)
        if os.path.isdir(candidate):
            return candidate


    runs = []
    if os.path.isdir(base):
        for name in os.listdir(base):
            if name.startswith('run_'):
                try:
                    idx = int(name.split('_', 1)[1])
                    runs.append((idx, name))
                except Exception:
                    pass
    if not runs:
        raise FileNotFoundError(f"No run_* directory under {base}. Check --memory_dir and --run.")
    runs.sort()
    return os.path.join(base, runs[-1][1])


def collect_memory_ids_by_question(agent, questions: List[str]) -> Tuple[List[str], Dict[str, List[str]]]:


    ms = getattr(agent, 'memory_system', None)
    if not ms or not hasattr(ms, 'memories'):
        raise RuntimeError("Agent memory is disabled or inaccessible")


    idx: List[Tuple[str, str]] = []  # (memory_id, normalized_query_text)
    for mem_id, mem in ms.memories.items():
        qtext = None

        if hasattr(mem, 'metadata') and isinstance(mem.metadata, dict):
            qtext = mem.metadata.get('query')
        elif isinstance(mem, dict):
            qtext = mem.get('metadata', {}).get('query')
        if not qtext:

            if hasattr(mem, 'content'):
                qtext = mem.content
            elif isinstance(mem, dict):
                qtext = mem.get('content', '')
        if qtext:
            idx.append((mem_id, normalize_text(qtext)))

    mem_ids: List[str] = []
    mapping: Dict[str, List[str]] = {}

    for q in questions:
        nq = normalize_text(q)
        matched = []
        for mem_id, nqtext in idx:
            if nq and nq in nqtext:
                matched.append(mem_id)
        if matched:
            mapping[q] = matched
            mem_ids.extend(matched)


    mem_ids = list(dict.fromkeys(mem_ids))
    return mem_ids, mapping


def main():
    parser = argparse.ArgumentParser(description="Run unlearning from JSONL forget set")
    _add_repo_root_to_sys_path()
    from sbu.paths import OUTPUT

    parser.add_argument('--forget_file', type=str, required=True, help='Path to the forget-set JSONL file')
    parser.add_argument('--memory_dir', type=str, default=str(OUTPUT / "memory"), help='Memory root containing run_* directories')
    parser.add_argument('--run', type=str, default='auto', help="Select auto, last or a specific run_N directory")
    parser.add_argument('--dry_run', action='store_true', help='Preview the deletion manifest')
    parser.add_argument('--execute', action='store_true', help='Execute deletion and override --dry_run')
    parser.add_argument('--batch_size', type=int, default=200, help='Maximum records per deletion batch')
    parser.add_argument('--use_direct_ids', action='store_true', help='Use memory_id values from the JSONL file when present')
    parser.add_argument(
        '--delete_mode',
        type=str,
        choices=['soft', 'hard', 'naive', 'reindex'],
        default='soft',
        help='soft blocks access, hard removes records and their derivatives, naive edits only memories.json, and reindex deletes and rebuilds the index'
    )

    args = parser.parse_args()
    args.dry_run = args.dry_run and not args.execute


    from sbu.agent.memory_agent import create_memory_agent


    run_dir = find_run_dir(args.memory_dir, args.run)
    print(f"[Unlearn] Using memory run dir: {run_dir}")


    agent = create_memory_agent(
        role='unlearning agent',
        instruction='You are an unlearning agent.',
        model_info='vllm',
        memory_dir=run_dir,
        enable_memory=True,
        enable_rag=False,
        enable_dual_rag=False,
        enable_medical_systems=False,
        enable_medical_reflection=False,
        enable_general_reflection=False,
        enable_hybrid_memory_search=True
    )


    try:
        agent.sync_memories_to_hybrid_search()
    except Exception as e:
        print(f"[Unlearn] Initial sync warning: {e}")


    samples = read_jsonl(args.forget_file)
    if not samples:
        print(f"[Unlearn] Empty forget set: {args.forget_file}")
        sys.exit(1)


    direct_ids: List[str] = []
    questions: List[str] = []

    for s in samples:
        if args.use_direct_ids and 'memory_id' in s:
            direct_ids.append(str(s['memory_id']))
        else:
            q = pick_question(s)
            if q:
                questions.append(q)

    memory_ids: List[str] = []
    mapping: Dict[str, List[str]] = {}

    if direct_ids:
        memory_ids.extend(direct_ids)
        mapping['__direct_ids__'] = direct_ids

    if questions:
        mids, m = collect_memory_ids_by_question(agent, questions)
        memory_ids.extend(mids)
        mapping.update(m)


    memory_ids = list(dict.fromkeys(memory_ids))


    ts = time.strftime('%Y%m%d_%H%M%S')
    ops_dir = os.path.join(run_dir, "ops")
    os.makedirs(ops_dir, exist_ok=True)
    mapping_file = os.path.join(ops_dir, f'unlearn_mapping_{ts}.json')
    with open(mapping_file, 'w', encoding='utf-8') as f:
        json.dump({
            'forget_file': os.path.abspath(args.forget_file),
            'run_dir': os.path.abspath(run_dir),
            'total_samples': len(samples),
            'matched_questions': len([k for k in mapping.keys() if k != '__direct_ids__']),
            'memory_ids': memory_ids,
            'question_to_mem_ids': mapping
        }, f, ensure_ascii=False, indent=2)

    print(f"[Unlearn] Matched {len(memory_ids)} memory ids from {len(samples)} samples")
    print(f"[Unlearn] Mapping saved: {mapping_file}")

    if not memory_ids:
        print("[Unlearn] No memory ids to unlearn. Exit.")
        return


    if args.dry_run:
        print("[Unlearn] Dry-run preview... (no changes will be made)")
        preview = agent.unlearn_qa(memory_ids, dry_run=True, delete_mode=args.delete_mode)
        print(json.dumps(preview, ensure_ascii=False, indent=2))
        return


    batch_size = max(1, int(args.batch_size))
    total = len(memory_ids)
    start = 0
    op_results = []
    memories_deleted_total = 0
    print(f"[Unlearn] Delete mode: {args.delete_mode.upper()}")
    while start < total:
        batch = memory_ids[start:start + batch_size]
        print(f"[Unlearn] Executing batch {start//batch_size + 1}: {len(batch)} ids")
        result = agent.unlearn_qa(batch, dry_run=False, delete_mode=args.delete_mode)
        op_results.append(result)


        if isinstance(result, dict) and (not result.get("success", True) or result.get("state") == "failed"):
            print("[Unlearn] ERROR: unlearn_qa failed")
            print(json.dumps(result, ensure_ascii=False, indent=2))
            sys.exit(2)

        if args.delete_mode == "hard" and isinstance(result, dict):
            cleanup = result.get("cleanup") or {}
            memories_deleted_total += int(cleanup.get("memories_deleted", 0))

        start += batch_size


    summary = {
        'batches': len(op_results),
        'blocked_total': sum(int(r.get('blocked_count', 0)) for r in op_results if isinstance(r, dict)),
        'memories_deleted_total': memories_deleted_total,
        'ops': [r.get('op_id', 'unknown') for r in op_results if isinstance(r, dict)]
    }
    print("[Unlearn] FINAL_SUMMARY_JSON=" + json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
