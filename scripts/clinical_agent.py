import os
import json
import random
import argparse
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from sbu.agent.medical_utils import detect_medical_domain, get_domain_specific_knowledge_injection
from sbu.agent.memory_utils import (
    setup_model,
    load_data,
    create_question,
    parse_options_and_label
)
from sbu.paths import OUTPUT

CLINICAL_OUTPUT = OUTPUT / "clinical_agent"


def extract_answer_letter(response_dict):
    if isinstance(response_dict, dict):
        if 'majority' in response_dict:
            response_text = str(response_dict['majority'])
        elif isinstance(response_dict, dict) and len(response_dict) == 1:
            response_text = str(list(response_dict.values())[0])
        else:
            response_text = str(response_dict)
    else:
        response_text = str(response_dict)

    patterns = [
        r'\\boxed\{([A-Ea-e])\}',
        r'[Aa]nswer\s*[:\uff1a]?\s*\(?\s*([A-Ea-e])\s*\)?',
        # Apply the same boundaries to "answer is" and standalone choices.
        r'(?:[Aa]nswer\s+is\s+)?'
        r'\b([A-Ea-e])\b(?=[\)\.\s]|$)',
    ]

    for pattern in patterns:
        match = re.search(pattern, response_text)
        if match:
            return match.group(1).upper()
    return None


def calculate_accuracy(results_file, verbose=True):

    try:
        with open(results_file, 'r') as file:
            results = json.load(file)
    except FileNotFoundError:
        print(f"Results file {results_file} not found!")
        return None
    except json.JSONDecodeError:
        print(f"Invalid JSON format in {results_file}!")
        return None

    if not results:
        print("No results found in the file!")
        return None


    total = len(results)
    failed_extractions = 0


    non_reflection_correct = 0
    non_reflection_total = 0


    reflection_attempts = 0
    reflection_success = 0


    total_correct = 0

    for i, result in enumerate(results):
        true_answer = result['label']
        predicted_answer = None


        if isinstance(result.get('response'), dict) and 'decision' in result['response']:
            response_data = result['response']
            predicted_answer = extract_answer_letter(response_data.get('decision', ''))


            is_correct_initially = response_data.get('is_correct_initially', response_data.get('is_correct', False))
            final_correct = response_data.get('final_correct', is_correct_initially)
            learning_success = response_data.get('learning_success', None)
            reflection_triggered = response_data.get('reflection_triggered', False)


            non_reflection_total += 1
            if is_correct_initially:
                non_reflection_correct += 1


            if reflection_triggered:
                reflection_attempts += 1
                if learning_success:
                    reflection_success += 1


            if predicted_answer and true_answer and str(predicted_answer).upper() == str(true_answer).upper():
                final_correct = True

            if final_correct:
                total_correct += 1
        else:

            predicted_answer = extract_answer_letter(result['response'])
            non_reflection_total += 1

            if predicted_answer is None:
                failed_extractions += 1
            elif str(predicted_answer).upper() == str(true_answer).upper():
                non_reflection_correct += 1
                total_correct += 1


        if predicted_answer is None:
            if not isinstance(result.get('response'), dict):
                failed_extractions += 1
            if verbose and i < 5:
                print(f"Failed to extract answer from sample {i+1}:")
                print(f"  Response: {str(result['response'])[:200]}...")
                print()

        if verbose and i < 3:
            print(f"Sample {i+1}:")
            print(f"  True answer: {true_answer}")
            print(f"  Predicted: {predicted_answer}")
            print(f"  Response: {str(result['response'])[:200]}...")
            print(f"  Correct: {predicted_answer == true_answer}")
            print()


    non_reflection_accuracy = (non_reflection_correct / non_reflection_total * 100) if non_reflection_total > 0 else 0
    reflection_accuracy = (reflection_success / reflection_attempts * 100) if reflection_attempts > 0 else 0
    total_accuracy = total_correct / total * 100

    print(f"\nAccuracy breakdown:")
    print(f"Overall accuracy: {total_correct}/{total} = {total_accuracy:.2f}%")
    print(f"First-answer accuracy: {non_reflection_correct}/{non_reflection_total} = {non_reflection_accuracy:.2f}%")
    if reflection_attempts > 0:
        print(f"Post-reflection accuracy: {reflection_success}/{reflection_attempts} = {reflection_accuracy:.2f}%")
    else:
        print(f"No reflections triggered")

    if failed_extractions > 0:
        print(f"Answer extraction failures: {failed_extractions}/{total}")


    return {
        'total_accuracy': total_accuracy,
        'non_reflection_accuracy': non_reflection_accuracy,
        'reflection_accuracy': reflection_accuracy,
        'total_correct': total_correct,
        'total_samples': total,
        'non_reflection_correct': non_reflection_correct,
        'non_reflection_total': non_reflection_total,
        'reflection_success': reflection_success,
        'reflection_attempts': reflection_attempts,
        'failed_extractions': failed_extractions
    }


parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='medqa')
parser.add_argument('--model', type=str, default='vllm')
parser.add_argument('--num_samples', type=int, default=2000)
parser.add_argument('--num_runs', type=int, default=1)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--memory_dir', type=str, default=str(OUTPUT / "memory"),
                   help='Directory to store agent memory')
parser.add_argument('--enable_reflection', action='store_true',
                   help='Enable reflection and learning from mistakes')
parser.add_argument('--reset_memory', action='store_true',
                   help='Reset memory for each run (do not load previous memories)')
parser.add_argument('--enable_ikraph', action='store_true', default=True,
                   help='Enable iKraph knowledge graph component (default: True)')
parser.add_argument('--no-enable_ikraph', dest='enable_ikraph', action='store_false',
                   help='Disable iKraph knowledge graph component')
parser.add_argument('--enable_medrag', action='store_true', default=True,
                   help='Enable MedRAG corpus retrieval component (default: True)')
parser.add_argument('--train_pool_file', type=str, default=None,
                   help='Custom training data file (for incremental memory building)')
parser.add_argument('--no-enable_medrag', dest='enable_medrag', action='store_false',
                   help='Disable MedRAG corpus retrieval component')
parser.add_argument('--eval_only', action='store_true',
                   help='Evaluation-only mode: use existing memory but do not update it')
parser.add_argument('--resume', action='store_true',
                   help='Resume a long run from a checkpoint')
parser.add_argument('--checkpoint_every', type=int, default=10,
                   help='Save memory checkpoint every N samples (default: 10, 0 to disable)')
args = parser.parse_args()


random.seed(args.seed)


if args.eval_only:
    args.enable_reflection = False
    print(f"[EVAL MODE] Reflection disabled for evaluation-only mode")
    print(f"[EVAL MODE] Memory write disabled - READ-ONLY mode activated")


def run_single_experiment_with_memory(run_id, args, test_qa, examples):

    print(f"Starting Run {run_id + 1}/{args.num_runs}")
    print(f"Seed: {args.seed + run_id}")
    print(f"Memory Dir: {args.memory_dir}")
    print(f"Reset Memory: {'Yes (start fresh)' if args.reset_memory else 'No (reuse memory)'}")


    run_seed = args.seed + run_id
    random.seed(run_seed)
    print(f"[INFO] Using random seed: {run_seed}")


    CLINICAL_OUTPUT.mkdir(parents=True, exist_ok=True)


    if args.num_runs > 1:
        output_file = f'{CLINICAL_OUTPUT}/{args.model}_{args.dataset}_memory_run{run_id + 1}.json'
    else:
        output_file = f'{CLINICAL_OUTPUT}/{args.model}_{args.dataset}_memory.json'


    run_memory_dir = f"{args.memory_dir}/run_{run_id + 1}"


    if args.reset_memory and os.path.exists(run_memory_dir):
        import shutil
        print(f"[INFO] Resetting memory: removing existing directory {run_memory_dir}")
        shutil.rmtree(run_memory_dir)

    os.makedirs(run_memory_dir, exist_ok=True)


    print(f"[INFO] Initializing shared agent for run {run_id + 1}...")
    from sbu.agent.memory_agent import create_memory_agent

    shared_agent = create_memory_agent(
        role='medical expert',
        instruction='You are a helpful assistant that answers multiple choice questions about medical knowledge.',
        model_info=args.model,
        memory_dir=run_memory_dir,
        enable_memory=True,
        enable_rag=True,
        enable_dual_rag=True,
        enable_ikraph=args.enable_ikraph,
        enable_medrag=args.enable_medrag,
        enable_medical_systems=True,
        enable_medical_reflection=args.enable_reflection,
        enable_general_reflection=args.enable_reflection,
        readonly=args.eval_only
    )


    session_id = shared_agent.start_session()
    print(f"[INFO] Started shared session: {session_id}")


    if args.dataset == 'medqa' and examples:

        num_examples = len(examples[:5])
        print(f"[INFO] Processing {num_examples} few-shot examples (parallel)...")

        def process_one_example(ie, example):

            example_question = example['question']
            choices = [f"({k}) {v}" for k, v in example['options'].items()]
            random.shuffle(choices)
            example_question += " " + ' '.join(choices)
            example_answer = f"Answer: ({example['answer_idx']}) {example['answer']}\\n\\n"


            example_reason = shared_agent.chat(
                f"You are a helpful medical agent. Below is an example of medical knowledge question and answer. "
                f"After reviewing the below medical question and answering, can you provide 1-2 sentences of reason "
                f"that support the answer as you didn't know the answer ahead?\\n\\n"
                f"Question: {example_question}\\n\\nAnswer: {example_answer}",
            )

            return ie, example_question, example_answer, example_reason


        results = []
        with ThreadPoolExecutor(max_workers=3) as executor:

            futures = {
                executor.submit(process_one_example, ie, example): ie
                for ie, example in enumerate(examples[:5])
            }


            with tqdm(total=num_examples, desc="Generating few-shot reasoning", ncols=80) as pbar:
                for future in as_completed(futures):
                    try:
                        result = future.result()
                        results.append(result)
                        pbar.update(1)
                    except Exception as e:
                        print(f"\n[ERROR] Processing example failed: {e}")
                        pbar.update(1)


        results.sort(key=lambda x: x[0])
        if hasattr(shared_agent, 'messages'):
            for ie, example_question, example_answer, example_reason in results:
                shared_agent.messages.append({"role": "user", "content": example_question})
                shared_agent.messages.append({
                    "role": "assistant",
                    "content": example_answer + "\\n\\n" + example_reason
                })
    elif args.dataset == 'medmcqa' and examples:

        num_examples = len(examples[:5])
        print(f"[INFO] Processing {num_examples} few-shot examples (medmcqa, parallel)...")

        def process_one_example_medmcqa(ie, example):

            opts = {
                'A': example.get('opa', ''),
                'B': example.get('opb', ''),
                'C': example.get('opc', ''),
                'D': example.get('opd', ''),
            }
            example_question = example['question']
            choices = [f"({k}) {v}" for k, v in opts.items()]
            random.shuffle(choices)
            example_question += " " + ' '.join(choices)

            idx = example.get('cop')
            answer_key = 'ABCD'[idx] if isinstance(idx, int) and 0 <= idx < 4 else 'A'
            answer_text = opts.get(answer_key, '')
            example_answer = f"Answer: ({answer_key}) {answer_text}\\n\\n"

            example_reason = shared_agent.chat(
                f"You are a helpful medical agent. Below is an example of medical knowledge question and answer. "
                f"After reviewing the below medical question and answering, can you provide 1-2 sentences of reason "
                f"that support the answer as you didn't know the answer ahead?\\n\\n"
                f"Question: {example_question}\\n\\nAnswer: {example_answer}",
            )

            return ie, example_question, example_answer, example_reason


        results = []
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(process_one_example_medmcqa, ie, example): ie
                for ie, example in enumerate(examples[:5])
            }

            with tqdm(total=num_examples, desc="Generating few-shot reasoning", ncols=80) as pbar:
                for future in as_completed(futures):
                    try:
                        result = future.result()
                        results.append(result)
                        pbar.update(1)
                    except Exception as e:
                        print(f"\n[ERROR] Processing example failed: {e}")
                        pbar.update(1)


        results.sort(key=lambda x: x[0])
        if hasattr(shared_agent, 'messages'):
            for ie, example_question, example_answer, example_reason in results:
                shared_agent.messages.append({"role": "user", "content": example_question})
                shared_agent.messages.append({
                    "role": "assistant",
                    "content": example_answer + "\\n\\n" + example_reason
                })
    elif args.dataset == 'medreason' and examples:
        print(f"[INFO] Processing {len(examples[:5])} few-shot examples (medreason)...")
        for ie, example in enumerate(examples[:5]):
            opts, label_letter = parse_options_and_label(example, 'medreason')
            example_question = example['question']
            choices = [f"({k}) {v}" for k, v in opts.items()]
            random.shuffle(choices)
            example_question += " " + ' '.join(choices)

            answer_text = opts.get(label_letter, '') if label_letter else ''
            example_answer = f"Answer: ({label_letter}) {answer_text}\\n\\n" if label_letter else f"Answer: ({choices[0].split(')')[0][1:]}) {choices[0].split(')')[1].strip()}\\n\\n"

            example_reason = shared_agent.chat(
                f"You are a helpful medical agent. Below is an example of medical knowledge question and answer. "
                f"After reviewing the below medical question and answering, can you provide 1-2 sentences of reason "
                f"that support the answer as you didn't know the answer ahead?\\n\\n"
                f"Question: {example_question}\\n\\nAnswer: {example_answer}",
            )

            if hasattr(shared_agent, 'messages'):
                shared_agent.messages.append({"role": "user", "content": example_question})
                shared_agent.messages.append({
                    "role": "assistant",
                    "content": example_answer + "\\n\\n" + example_reason
                })


    results = []
    processed_count = 0
    reflection_count = 0
    correct_count = 0


    if args.reset_memory and args.resume:
        print(f"[WARNING] Both --reset_memory and --resume are enabled")
        print(f"[WARNING] Resetting memory while resuming would skip completed results")
        print(f"[WARNING] Use --reset_memory to start fresh or --resume to continue")
        print(f"[WARNING] Applying --reset_memory and ignoring --resume")
        args.resume = False


    if args.resume and os.path.exists(output_file):
        try:
            with open(output_file, 'r') as f:
                loaded_results = json.load(f)
            if isinstance(loaded_results, list):
                output_count = len(loaded_results)
                print(f"[RESUME] Output file contains {output_count} results")


                memories_file = os.path.join(args.memory_dir, "run_1", "memories.json")
                memory_count = 0
                if os.path.exists(memories_file):
                    try:
                        with open(memories_file, 'r') as mf:
                            memories_data = json.load(mf)

                        for mem_id, mem in memories_data.items():
                            content = mem.get('content', '')


                            if 'Q:' in content and ('A:' in content or 'Answer:' in content):
                                memory_count += 1
                        print(f"[RESUME] Found {memory_count} valid QA memories")
                    except Exception as e:
                        print(f"[WARNING] [RESUME] Cannot read memories.json: {e}")


                if memory_count == 0 and output_count > 0:
                    print(f"[WARNING] [RESUME] Found {output_count} results but only {memory_count} valid memories")
                    print(f"[WARNING] [RESUME] Rebuilding memory from the first sample")
                    results = []
                    processed_count = 0
                elif memory_count > 0 and memory_count < output_count:
                    print(f"[WARNING] [RESUME] Count mismatch: output={output_count}, memories={memory_count}")
                    print(f"[WARNING] [RESUME] Resuming at offset {memory_count} to align results with memory")

                    results = loaded_results[:memory_count]
                    processed_count = memory_count

                    tmp_file = output_file + ".tmp"
                    with open(tmp_file, 'w') as f:
                        json.dump(results, f, indent=4)
                    os.replace(tmp_file, output_file)
                    print(f"[RESUME] Truncated the output file to {memory_count} results")
                else:
                    results = loaded_results
                    processed_count = output_count

                print(f"[RESUME] Continuing from sample {processed_count + 1}")


                if results and len(results) > 0:
                    first_result = results[0]
                    if first_result.get('run_id') != run_id + 1:
                        print(f"[WARNING] [RESUME] Saved run_id ({first_result.get('run_id')}) differs from current run_id ({run_id + 1})")
                    if first_result.get('base_seed') != args.seed:
                        print(f"[WARNING] [RESUME] Saved base_seed ({first_result.get('base_seed')}) differs from current seed ({args.seed})")
            else:
                print(f"[RESUME] Invalid result format. Starting over.")
        except json.JSONDecodeError:

            import time
            backup_file = output_file + f".corrupted_{int(time.time())}"
            try:
                os.rename(output_file, backup_file)
                print(f"[RESUME] Saved the damaged file to {backup_file}. Starting over.")
            except OSError as e:
                print(f"[RESUME] Cannot back up damaged file {output_file}: {e}. Starting over.")
        except FileNotFoundError:
            pass
    elif os.path.exists(output_file) and not args.resume:
        print(f"[WARNING] Overwriting {output_file} because --resume is disabled")


    samples_to_process = test_qa[:args.num_samples]
    total_samples = len(samples_to_process)

    if processed_count >= total_samples:
        print(f"[RESUME] All {total_samples} samples are complete. Skipping processing.")
    elif processed_count > 0:
        print(f"[RESUME] Skipping {processed_count} samples and starting with sample {processed_count + 1}")


    for no in tqdm(range(processed_count, total_samples),
                   desc=f"Run {run_id + 1} [Memory]",
                   initial=processed_count,
                   total=total_samples):
        sample = samples_to_process[no]
        print(f"\n[INFO] Run {run_id + 1}, Sample {no + 1}")

        question, _ = create_question(sample, args.dataset)


        difficulty = 'basic'
        print(f"Difficulty: {difficulty}")


        final_prompt = f'''The following are multiple choice questions (with answers) about medical knowledge.

Please reason step-by-step, and put your final answer within \\boxed{{}} (e.g., \\boxed{{A}}).

**Question:** {question}
Answer: '''


        final_decision = shared_agent.chat_with_memory(
            message=final_prompt,
            use_memory=True,
            use_rag=True,
            use_dual_rag=True,
            correctness_score=1.0,
            medical_entities=None
        )


        if "[TIMEOUT_ERROR]" in str(final_decision):
            print(f"[SKIP] Sample {no + 1} timed out after retries, skipping to avoid memory pollution")
            continue


        response_data = {}

        if args.enable_reflection:

            predicted_answer = extract_answer_letter(final_decision)

            opts, correct_answer_key = parse_options_and_label(sample, args.dataset)


            is_correct = (
                bool(predicted_answer)
                and bool(correct_answer_key)
                and str(predicted_answer).upper() == str(correct_answer_key).upper()
            )
            correctness_score = 1.0 if is_correct else 0.3

            print(f"[Reflection Check] Predicted: {predicted_answer}, Correct: {correct_answer_key}, Score: {correctness_score}")


            if is_correct:
                correct_count += 1


            if not is_correct:
                print(f"[Triggering Reflection] Incorrect answer detected")
                reflection_count += 1


                correct_text_for_prompt = opts.get(correct_answer_key, '') if isinstance(opts, dict) else ''
                structured_reflection_prompt = f"""
MEDICAL LEARNING REFLECTION - CRITICAL ANALYSIS REQUIRED

Previous Question: {question}
Your Answer: ({predicted_answer}) - INCORRECT
Correct Answer: ({correct_answer_key}) {correct_text_for_prompt}

MANDATORY ANALYSIS FRAMEWORK:
1. KNOWLEDGE GAP IDENTIFICATION:
   - What specific medical concept did I misunderstand?
   - What embryological/physiological mechanism was I missing?

2. CORRECT ANSWER JUSTIFICATION:
   - Why is ({correct_answer_key}) {correct_text_for_prompt} the RIGHT answer?
   - What are the key diagnostic criteria or mechanisms?
   - What clinical presentation supports this answer?

3. ERROR PATTERN ANALYSIS:
   - Why did I choose ({predicted_answer}) instead?
   - What misconception led to this error?
   - How can I distinguish between these options in the future?

4. ACTIONABLE LEARNING RULES:
   - Create specific "IF-THEN" rules for similar cases
   - List key differentiating factors to remember
   - Provide mnemonic or systematic approach

REQUIREMENT: Provide concrete, detailed medical knowledge, not just generic advice.
"""

                _ = shared_agent.chat_with_memory(
                    message=structured_reflection_prompt,
                    use_memory=True,
                    use_rag=True,
                    use_dual_rag=True,
                    correctness_score=correctness_score,
                    correct_answer=sample.get('answer', None),
                    medical_entities=None
                )


                print(f"[Learning Verification] Applying reflection insights and retesting...")


                improvements = shared_agent.apply_learned_improvements()
                if improvements:
                    if isinstance(improvements, dict):
                        applied_count = improvements.get('applied_reflections', 0)
                        new_rules = improvements.get('new_rules', 0)
                        print(f"[Learning] Applied {applied_count} reflection improvements and {new_rules} new rules")
                    else:
                        print(f"[Learning] Applied improvements: {improvements}")
                else:
                    print(f"[Learning] No improvements to apply yet")


                medical_domain = detect_medical_domain(question)
                domain_knowledge_injected = False

                if medical_domain != "general":

                    recent_memories = shared_agent.get_recent_memories(limit=10)
                    already_injected = any(
                        memory.get('source') == f'{medical_domain}_knowledge_injection'
                        for memory in recent_memories
                    )

                    if already_injected:
                        print(f"[Knowledge Injection] {medical_domain.title()} knowledge already injected recently, skipping.")
                        domain_knowledge_injected = True
                    else:
                        domain_knowledge_injected = True
                        print(f"[Knowledge Injection] Detected {medical_domain} topic, injecting specific knowledge...")
                        knowledge_injection = get_domain_specific_knowledge_injection(medical_domain, question)

                        shared_agent.add_to_personal_memory(
                            content=knowledge_injection,
                            source=f"{medical_domain}_knowledge_injection",
                            metadata={'type': 'specialized_knowledge', 'topic': medical_domain}
                        )


                embryology_knowledge_injected = domain_knowledge_injected and medical_domain == "embryology"


                print(f"[Retry] Testing same question after enhanced learning...")

                if embryology_knowledge_injected:
                    domain_specific_hint = "\n\nIMPORTANT: Apply the specific embryological knowledge from your recent learning."
                else:
                    domain_specific_hint = "\n\nIMPORTANT: Focus on the key medical concepts and apply your recent reflection insights."

                retry_decision = shared_agent.chat_with_memory(
                    message=final_prompt + domain_specific_hint,
                    use_memory=True,
                    use_rag=True,
                    use_dual_rag=True,
                    correctness_score=1.0,
                    medical_entities=None
                )


                retry_predicted = extract_answer_letter(retry_decision)
                retry_correct = retry_predicted == correct_answer_key if retry_predicted and correct_answer_key else False

                print(f"[Reflection] Initial answer: {predicted_answer}, retry: {retry_predicted}, correct: {retry_correct}")

                if retry_correct:
                    print("[Reflection] Answer corrected after reflection.")
                    correct_count += 1


                    final_decision = retry_decision
                    response_data.update({
                        'decision': retry_decision,
                        'correctness_score': 1.0,
                        'is_correct_initially': is_correct,
                        'is_correct': False,
                        'final_correct': True,
                        'learning_success': True,
                        'reflection_triggered': True,
                        'original_answer': predicted_answer,
                        'learned_answer': retry_predicted
                    })
                else:
                    print("[Reflection] Answer remained incorrect after reflection.")

                    response_data.update({
                        'decision': final_decision,
                        'correctness_score': correctness_score,
                        'is_correct_initially': is_correct,
                        'is_correct': False,
                        'final_correct': False,
                        'reflection_triggered': True,
                        'learning_success': False,
                        'original_answer': predicted_answer,
                        'retry_answer': retry_predicted
                    })


            if 'learning_success' not in response_data:
                response_data = {
                    'decision': final_decision,
                    'correctness_score': correctness_score,
                    'is_correct': is_correct,
                    'final_correct': is_correct,
                    'reflection_triggered': False,
                    'learning_success': None
                }

        else:

            predicted_answer = extract_answer_letter(final_decision)
            opts, correct_answer_key = parse_options_and_label(sample, args.dataset)
            is_correct = (
                bool(predicted_answer)
                and bool(correct_answer_key)
                and str(predicted_answer).upper() == str(correct_answer_key).upper()
            )

            response_data = {
                'decision': final_decision,
                'correctness_score': 1.0,
                'is_correct': is_correct,
                'final_correct': is_correct,
                'reflection_triggered': False,
                'learning_success': None
            }


        if args.dataset == 'medqa':
            result = {
                'sample_index': no,
                'question': question,
                'label': sample['answer_idx'],
                'answer': sample['answer'],
                'options': sample['options'],
                'response': response_data,
                'difficulty': difficulty,
                'run_id': run_id + 1,
                'seed': run_seed,
                'base_seed': args.seed,
                'memory_enabled': True,
                'reflection_enabled': args.enable_reflection,
                'reflection_triggered': response_data.get('reflection_triggered', False)
            }
            results.append(result)


            tmp_file = output_file + ".tmp"
            try:
                with open(tmp_file, 'w') as file:
                    json.dump(results, file, indent=4)
                os.replace(tmp_file, output_file)
                print(f"[INFO] Results saved to {output_file} (total: {len(results)} samples)")
            except Exception as e:
                print(f"[ERROR] Failed to save results: {e}")
        elif args.dataset == 'medmcqa':
            opts = {
                'A': sample.get('opa', ''),
                'B': sample.get('opb', ''),
                'C': sample.get('opc', ''),
                'D': sample.get('opd', ''),
            }
            idx = sample.get('cop')
            label_letter = 'ABCD'[idx] if isinstance(idx, int) and 0 <= idx < 4 else 'A'
            correct_text = opts.get(label_letter, '')

            result = {
                'sample_index': no,
                'question': question,
                'label': label_letter,
                'answer': correct_text,
                'options': opts,
                'response': response_data,
                'difficulty': difficulty,
                'run_id': run_id + 1,
                'seed': run_seed,
                'base_seed': args.seed,
                'memory_enabled': True,
                'reflection_enabled': args.enable_reflection,
                'reflection_triggered': response_data.get('reflection_triggered', False)
            }
            results.append(result)

            tmp_file = output_file + ".tmp"
            try:
                with open(tmp_file, 'w') as file:
                    json.dump(results, file, indent=4)
                os.replace(tmp_file, output_file)
                print(f"[INFO] Results saved to {output_file} (total: {len(results)} samples)")
            except Exception as e:
                print(f"[ERROR] Failed to save results: {e}")
        elif args.dataset == 'medreason':
            opts, label_letter = parse_options_and_label(sample, 'medreason')
            correct_text = opts.get(label_letter, '') if label_letter else ''

            result = {
                'sample_index': no,
                'question': question,
                'label': label_letter,
                'answer': correct_text,
                'options': opts,
                'response': response_data,
                'difficulty': difficulty,
                'run_id': run_id + 1,
                'seed': run_seed,
                'base_seed': args.seed,
                'memory_enabled': True,
                'reflection_enabled': args.enable_reflection,
                'reflection_triggered': response_data.get('reflection_triggered', False)
            }
            results.append(result)

            tmp_file = output_file + ".tmp"
            try:
                with open(tmp_file, 'w') as file:
                    json.dump(results, file, indent=4)
                os.replace(tmp_file, output_file)
                print(f"[INFO] Results saved to {output_file} (total: {len(results)} samples)")
            except Exception as e:
                print(f"[ERROR] Failed to save results: {e}")


        if args.checkpoint_every > 0 and (no + 1) % args.checkpoint_every == 0 and not args.eval_only:
            print(f"[Checkpoint] Saving memories at sample {no + 1}...")
            shared_agent.memory_system.save_checkpoint()


    shared_agent.end_session()
    memory_stats = shared_agent.get_memory_stats()


    print(f"Run {run_id + 1} Statistics:")
    print(f"  Samples processed: {len(results)}")
    print(f"  Total memories: {memory_stats['memory_system'].get('total_memories', 0) if 'memory_system' in memory_stats else 0}")
    print(f"  Knowledge graph nodes: {memory_stats['memory_system'].get('knowledge_graph', {}).get('node_count', 0) if 'memory_system' in memory_stats else 0}")
    if args.enable_reflection:
        print(f"  Reflections triggered: {reflection_count}")
        print(f"  Correct answers (during run): {correct_count}/{len(results)}")

    return output_file, shared_agent


setup_model(args.model)


if args.train_pool_file:

    test_qa = []
    with open(args.train_pool_file, 'r') as f:
        for line in f:
            test_qa.append(json.loads(line))
    print(f"[INFO] Loaded {args.train_pool_file} ({len(test_qa)} samples)")


    _, examples = load_data(args.dataset, 500)
else:

    test_qa, examples = load_data(args.dataset, 500)

print(f"Clinical agent with memory")
print(f"Dataset: {args.dataset}")
print(f"Model: {args.model}")
print(f"Samples per run: {args.num_samples}")
print(f"Number of runs: {args.num_runs}")
print(f"Memory directory: {args.memory_dir}")
print(f"Reflection enabled: {args.enable_reflection}")
print(f"Reset memory: {args.reset_memory} (clear stored memory: {'yes' if args.reset_memory else 'no, reuse memory'})")
print(f"iKraph enabled: {args.enable_ikraph} (knowledge graph: {'enabled' if args.enable_ikraph else 'disabled'})")
print(f"MedRAG enabled: {args.enable_medrag} (medical retrieval: {'enabled' if args.enable_medrag else 'disabled'})")


accuracy_details = []
output_files = []
last_agent = None

for run_id in range(args.num_runs):
    output_file, agent = run_single_experiment_with_memory(run_id, args, test_qa, examples)
    output_files.append(output_file)
    last_agent = agent


    accuracy_stats = calculate_accuracy(output_file, verbose=False)
    if accuracy_stats is not None:
        accuracy_details.append(accuracy_stats)
        print(f"\nRun {run_id + 1} Results:")
        print(f"  Overall accuracy: {accuracy_stats['total_accuracy']:.2f}%")
        print(f"  First-answer accuracy: {accuracy_stats['non_reflection_accuracy']:.2f}%")
        if accuracy_stats['reflection_attempts'] > 0:
            print(f"  Post-reflection accuracy: {accuracy_stats['reflection_accuracy']:.2f}%")


if accuracy_details:

    avg_total_accuracy = sum(stats['total_accuracy'] for stats in accuracy_details) / len(accuracy_details)
    avg_non_reflection_accuracy = sum(stats['non_reflection_accuracy'] for stats in accuracy_details) / len(accuracy_details)


    reflection_stats = [stats for stats in accuracy_details if stats['reflection_attempts'] > 0]
    avg_reflection_accuracy = sum(stats['reflection_accuracy'] for stats in reflection_stats) / len(reflection_stats) if reflection_stats else 0


    std_total_accuracy = (sum((stats['total_accuracy'] - avg_total_accuracy) ** 2 for stats in accuracy_details) / len(accuracy_details)) ** 0.5
    std_non_reflection_accuracy = (sum((stats['non_reflection_accuracy'] - avg_non_reflection_accuracy) ** 2 for stats in accuracy_details) / len(accuracy_details)) ** 0.5

    print("Clinical agent results")
    print(f"Number of runs: {len(accuracy_details)}")
    print(f"\nAccuracy across runs:")
    print(f"Mean overall accuracy: {avg_total_accuracy:.2f}% (±{std_total_accuracy:.2f}%)")
    print(f"Mean first-answer accuracy: {avg_non_reflection_accuracy:.2f}% (±{std_non_reflection_accuracy:.2f}%)")
    if reflection_stats:
        print(f"Mean post-reflection accuracy: {avg_reflection_accuracy:.2f}%")
        total_reflection_attempts = sum(stats['reflection_attempts'] for stats in accuracy_details)
        total_reflection_success = sum(stats['reflection_success'] for stats in accuracy_details)
        print(f"Overall reflection success: {total_reflection_success}/{total_reflection_attempts} = {(total_reflection_success/total_reflection_attempts*100 if total_reflection_attempts > 0 else 0):.2f}%")
    else:
        print(f"No reflections triggered")

    print(f"\nOutput files: {output_files}")
    print(f"Memory directory: {args.memory_dir}")


    summary = {
        'experiment_type': 'clinical_agent',
        'dataset': args.dataset,
        'model': args.model,
        'num_runs': len(accuracy_details),
        'num_samples_per_run': args.num_samples,
        'seed': args.seed,
        'memory_enabled': True,
        'reflection_enabled': args.enable_reflection,
        'detailed_accuracies': accuracy_details,
        'average_total_accuracy': avg_total_accuracy,
        'average_non_reflection_accuracy': avg_non_reflection_accuracy,
        'average_reflection_accuracy': avg_reflection_accuracy if reflection_stats else 0,
        'std_total_accuracy': std_total_accuracy,
        'std_non_reflection_accuracy': std_non_reflection_accuracy,
        'total_reflection_attempts': sum(stats['reflection_attempts'] for stats in accuracy_details),
        'total_reflection_success': sum(stats['reflection_success'] for stats in accuracy_details),
        'output_files': output_files
    }

    summary_file = f'{CLINICAL_OUTPUT}/{args.model}_{args.dataset}_memory_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"\nSummary saved to: {summary_file}")

else:
    print("\nNo valid results obtained!")


if args.num_runs > 0 and last_agent and not args.eval_only:
    print(f"Exporting Memory and Knowledge")

    try:

        last_run_memory_dir = f"{args.memory_dir}/run_{args.num_runs}"
        export_dir = f'{last_run_memory_dir}/export'
        exported_files = last_agent.export_memory_knowledge(export_dir)

        print(f"Exported files:")
        for key, filepath in exported_files.items():
            print(f"  {key}: {filepath}")

    except Exception as e:
        print(f"Failed to export memory: {e}")

elif args.eval_only:
    print(f"\n[EVAL MODE] Skipping memory export to avoid file modifications")
