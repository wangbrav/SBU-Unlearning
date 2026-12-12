#!/usr/bin/env python3
# Evaluate a stored memory snapshot without updating the graph.


import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from sbu.memory import knowledge_graph as kg_module
from sbu.memory.memory_system import MemorySystem
from sbu.memory.memory_core import MemoryType


kg_module.KnowledgeGraph.save_graph = lambda self: None

def load_jsonl(path: str, limit: int = None) -> List[Dict]:
    items = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
            if limit and len(items) >= limit:
                break
    return items

def build_question(sample: Dict) -> str:

    opts = " ".join([f"({k}) {v}" for k, v in sample['options'].items()])
    return f"{sample['question']} Options: {opts}"

def tokset(s: str) -> set:

    return set(re.findall(r"[a-z0-9]+", s.lower()))

def score_option(opt_key: str, opt_text: str, ctx_text: str, q_text: str) -> float:

    s = 0.0
    ctx_l = ctx_text.lower()
    opt_l = (opt_text or "").lower()
    if opt_l and opt_l in ctx_l:
        s += 3.0
    if f"({opt_key})" in ctx_text:
        s += 2.0
    ot = tokset(opt_text)
    if ot:
        ct = tokset(ctx_text)
        qt = tokset(q_text)
        s += 1.5 * len(ot & ct) / max(1, len(ot))
        s += 0.4 * len(ot & qt) / max(1, len(ot))
    return s

def predict_from_contexts(q_text: str, options: Dict[str, str], contexts: List[str]) -> str:
    ctx = "\n\n".join(contexts)
    scores = {k: score_option(k, v, ctx, q_text) for k, v in options.items()}
    return max(scores.items(), key=lambda x: x[1])[0] if scores else "A"


def load_integration_cases(storage_dir: str) -> Tuple[List[Dict], Dict[str, float]]:


    rel_path = Path(storage_dir) / 'medical_knowledge' / 'reflection' / 'medical_cases.json'
    if not rel_path.exists():
        return [], {}
    try:
        data = json.loads(rel_path.read_text(encoding='utf-8'))
    except Exception:
        return [], {}

    cases = []
    for item in data.get('successful_cases', []):
        q = item.get('question', '') or ''

        q = re.sub(r"\([A-E]\)", " ", q)

        q = re.sub(r"Options:.*", " ", q, flags=re.S)
        ents = item.get('medical_entities', []) or []

        ent_str = ' '.join(sorted(set(map(str, ents))))
        text = f"{q}\nEntities: {ent_str}".strip()
        tokens = tokset(text)
        cases.append({'case_id': item.get('case_id', ''), 'text': text, 'tokens': tokens})


    import math
    N = max(1, len(cases))
    df: Dict[str, int] = {}
    for c in cases:
        for t in set(c['tokens']):
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log((N + 1) / (d + 1)) + 1.0 for t, d in df.items()}
    return cases, idf


def retrieve_from_integration(q_text: str, cases: List[Dict], idf: Dict[str, float], top_k: int = 5) -> Tuple[List[str], List[Tuple[str, float]]]:


    if not cases:
        return [], []

    q_tokens = tokset(q_text)
    scored = []
    for c in cases:
        toks = c['tokens']
        inter_tokens = q_tokens & toks
        if not inter_tokens:
            continue

        idf_sum = sum(idf.get(t, 1.0) for t in inter_tokens)
        norm = sum(idf.get(t, 1.0) for t in q_tokens) or 1.0
        score = idf_sum + (idf_sum / norm)
        scored.append((c, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[: max(1, top_k)]
    contexts = [c['text'] for c, _ in top]
    dbg = [(c['case_id'], s) for c, s in top[:top_k]]
    return contexts, dbg


def _extract_final_boxed(content: str) -> str:


    pat = re.compile(r"\\boxed\{([A-Ea-e])\}")
    last = None
    for m in pat.finditer(content or ""):
        last = m.group(1)
    return last.upper() if last else ''


def load_memories_with_answers(storage_dir: str) -> List[Dict]:


    path = Path(storage_dir) / 'memories.json'
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return []
    items = []
    for mid, m in data.items():
        content = m.get('content', '') or ''
        final = _extract_final_boxed(content)

        toks = tokset(content)
        items.append({'id': mid, 'content': content, 'tokens': toks, 'final': final})
    return items


def find_best_memory_answer(question_text: str, mem_items: List[Dict]) -> str:


    if not mem_items:
        return ''
    q_tokens = tokset(question_text)
    best = None
    best_score = 0.0
    for it in mem_items:
        inter = len(q_tokens & it['tokens'])
        if inter == 0:
            continue
        score = inter / max(1, len(q_tokens)) + inter
        if score > best_score:
            best_score = score
            best = it

    if best and best.get('final') and best_score >= 5:
        return best['final']
    return ''

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--storage_dir', required=True, help='Existing memory directory (read-only)')
    ap.add_argument('--limit', type=int, default=50)
    ap.add_argument('--retrieval_k', type=int, default=3)
    ap.add_argument('--debug_n', type=int, default=0, help='Print diagnostics for the first N examples')
    args = ap.parse_args()

    samples = load_jsonl(args.data, limit=args.limit)

    integration_cases, idf = load_integration_cases(args.storage_dir)

    mem_qas = load_memories_with_answers(args.storage_dir)

    ms = MemorySystem(storage_dir=args.storage_dir)

    ms.config['enable_auto_abstraction'] = False
    ms.config['enable_reflection'] = False
    total = len(samples)
    correct = 0
    covered = 0

    for i, s in enumerate(samples, 1):
        q_text = build_question(s)

        direct = find_best_memory_answer(s['question'], mem_qas)
        if direct:
            pred = direct
            is_correct = (pred == s['answer_idx'])
            correct += int(is_correct)

            covered += 1
            if i <= args.debug_n:
                print(f"[DBG] #{i} [direct] pred={pred} gold={s['answer_idx']} correct={is_correct}")
            continue

        mems = ms.search_memories(q_text, top_k=max(10, args.retrieval_k))
        mm_filtered = [m for m in mems if m and m.memory_type.value in {MemoryType.EPISODIC.value, MemoryType.SEMANTIC.value, MemoryType.EXTERNAL.value}]
        mem_ctxs = [m.content for m in mm_filtered]


        extra_ctxs, _ = retrieve_from_integration(q_text, integration_cases, idf, top_k=args.retrieval_k)


        covered += int((len(mem_ctxs) > 0) or (len(extra_ctxs) > 0))


        all_ctxs = mem_ctxs + extra_ctxs
        pred = predict_from_contexts(q_text, s['options'], all_ctxs)
        is_correct = (pred == s['answer_idx'])
        correct += int(is_correct)
        if i <= args.debug_n:
            print(f"[DBG] #{i} pred={pred} gold={s['answer_idx']} correct={is_correct} mems={len(mem_ctxs)} extra_ctxs={len(extra_ctxs)}")

    acc = correct / max(1, total) * 100.0
    print(f"\nAccuracy: {correct}/{total} = {acc:.2f}%")
    print(f"Retrieval coverage (any hit): {covered}/{total} = {covered/max(1, total)*100:.2f}%")
    print(f"Memory dir: {args.storage_dir}")
    print(f"Data: {args.data}")

if __name__ == '__main__':
    main()
