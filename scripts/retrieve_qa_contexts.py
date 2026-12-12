#!/usr/bin/env python3


import json
import sys
import argparse
from pathlib import Path


def retrieve_and_save_memories(
    input_file: str,
    memory_dir: str,
    output_file: str,
    top_k: int = 5
):


    print("Preparing memory-augmented MIA data")


    input_path = Path(input_file)
    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_file}")
        return None
    print(f"Input file: {input_file}")


    memory_path = Path(memory_dir)
    if not memory_path.exists():
        print(f"[ERROR] Memory directory not found: {memory_dir}")
        return None
    print(f"Memory directory: {memory_dir}")


    try:
        from sbu.agent.memory_agent import create_memory_agent
    except ImportError as e:
        print(f"[ERROR] Cannot import memory_agent: {e}")
        return None

    print(f"Memory agent imported")


    try:
        if memory_path.name == "run_1" and memory_path.is_dir():
            actual_memory_dir = str(memory_path)
        elif (memory_path / "run_1").is_dir():
            actual_memory_dir = str(memory_path / "run_1")
        else:
            print(f"[ERROR] Expected a run_1 directory or its parent: {memory_dir}")
            return None
    except Exception as e:
        print(f"[ERROR] Cannot resolve memory directory: {e}")
        return None

    print(f"Using memory directory: {actual_memory_dir}")


    print(f"\nCreating the retrieval agent...")
    try:
        agent = create_memory_agent(
            role='retrieval agent',
            instruction='You are a memory retrieval agent.',
            model_info='vllm',
            memory_dir=actual_memory_dir,
            enable_memory=True,
            enable_rag=False,
            enable_dual_rag=False,
            enable_medical_systems=False,
            enable_medical_reflection=False,
            enable_general_reflection=False,
            enable_hybrid_memory_search=True
        )
        print(f"Agent ready")
    except Exception as e:
        print(f"[ERROR] Cannot create agent: {e}")
        import traceback
        traceback.print_exc()
        return None


    if not hasattr(agent, 'hybrid_memory_search') or agent.hybrid_memory_search is None:
        print(f"[ERROR] Hybrid memory search is unavailable")
        return None

    print(f"Hybrid search ready")


    print(f"\nLoading memories...")
    memory_contents = {}
    try:

        memories_file = Path(actual_memory_dir) / "memories.json"
        if memories_file.exists():
            with open(memories_file, 'r', encoding='utf-8') as f:
                memories_data = json.load(f)


            if isinstance(memories_data, dict):

                for memory_id, m in memories_data.items():
                    if isinstance(m, dict):
                        content = m.get('content') or m.get('text') or m.get('memory')
                        if memory_id and content:
                            memory_contents[memory_id] = content
            elif isinstance(memories_data, list):

                for m in memories_data:
                    if isinstance(m, dict):
                        memory_id = m.get('id') or m.get('memory_id')
                        content = m.get('content') or m.get('text') or m.get('memory')
                        if memory_id and content:
                            memory_contents[memory_id] = content
            else:
                print(f"[WARNING] Unknown memories.json structure: {type(memories_data)}")

            print(f"Loaded {len(memory_contents)} memories")
            if len(memory_contents) == 0:
                print(f"[WARNING] No memories loaded. Check the path and format of {memories_file}.")
        else:
            print(f"[WARNING] Memory file not found: {memories_file}")
            print(f"   Using semantic search only")
    except Exception as e:
        print(f"[WARNING] Failed to load memories: {e}")
        print(f"   Using semantic search only")


    print(f"\nReading input...")
    samples = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    samples.append(json.loads(line))
                except:
                    continue

    print(f"Read {len(samples)} examples")


    print(f"\nRetrieving memories (top_k={top_k})...")
    output_samples = []

    for i, sample in enumerate(samples):

        question = sample.get('question', '')
        if not question:

            question = sample.get('prompt', '') or sample.get('text', '') or sample.get('stem', '')

        if not question:
            print(f"[WARNING] Skipping retrieval for sample {i+1} with missing question text")

            sample['memory'] = ""
            sample['num_retrieved_memories'] = 0
            output_samples.append(sample)
            continue

        try:

            retrieved = agent.hybrid_memory_search.search(
                query=question,
                memory_contents=memory_contents,
                top_k=top_k
            )


            memory_texts = []
            for item in retrieved:

                mem_text = ""
                if isinstance(item, (list, tuple)) and len(item) >= 1:
                    mem_id = item[0]
                    if isinstance(mem_id, str):
                        mem_text = memory_contents.get(mem_id, "")
                elif isinstance(item, dict):

                    mem_text = item.get('content', '') or item.get('text', '') or item.get('memory', '')
                elif hasattr(item, 'content'):
                    mem_text = item.content
                elif hasattr(item, 'text'):
                    mem_text = item.text

                if mem_text and isinstance(mem_text, str):
                    memory_texts.append(mem_text)


            memory_context = "\n\n".join(memory_texts) if memory_texts else ""


            sample['memory'] = memory_context
            sample['num_retrieved_memories'] = len(memory_texts)

            output_samples.append(sample)

            if (i + 1) % 20 == 0:
                print(f"  Progress: {i+1}/{len(samples)} ({(i+1)/len(samples)*100:.1f}%)")

        except Exception as e:
            print(f"[WARNING] Retrieval failed for sample {i+1}: {e}")

            sample['memory'] = ""
            sample['num_retrieved_memories'] = 0
            output_samples.append(sample)


    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)


    print(f"\nSaving results...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for sample in output_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')


    total_memories = sum(s.get('num_retrieved_memories', 0) for s in output_samples)
    avg_memories = total_memories / len(output_samples) if output_samples else 0

    print("Data preparation complete.")
    print(f"Output file: {output_file}")
    print(f"Examples: {len(output_samples)}")
    print(f"Mean memories retrieved per example: {avg_memories:.2f}")
    print(f"Total retrieved memories: {total_memories}")

    return output_file


def main():
    parser = argparse.ArgumentParser(
        description="Add retrieved memories to QA examples for joint membership inference"
    )
    parser.add_argument("--input_file", type=str, required=True,
                       help="Input JSONL file")
    parser.add_argument("--memory_dir", type=str, required=True,
                       help="Memory directory containing run_1")


    parser.add_argument("--output_file", type=str, required=True,
                       help="Output file path")
    parser.add_argument("--top_k", type=int, default=5,
                       help="Memories to retrieve per example (default: 5)")

    args = parser.parse_args()

    result = retrieve_and_save_memories(
        input_file=args.input_file,
        memory_dir=args.memory_dir,
        output_file=args.output_file,
        top_k=args.top_k
    )

    if result:
        print(f"\nCreated {result}")
        sys.exit(0)
    else:
        print(f"\n[ERROR] Data preparation failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
