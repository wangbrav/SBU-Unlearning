import random

from sbu.agent.memory_agent import create_memory_agent
from sbu.agent.qa import (
    Agent as BaseAgent, create_question, load_data, parse_options_and_label, setup_model,
)
from sbu.paths import OUTPUT

__all__ = [
    "create_question", "load_data", "parse_options_and_label", "setup_model",
    "process_basic_query_with_memory",
]


def process_basic_query_with_memory(question, examples, model, args,
                                   memory_dir=str(OUTPUT / "memory"),
                                   correct_answer=None,
                                   enable_reflection=True,
                                   return_detailed=False):


    print(f"[Memory System] Initializing agent with memory capabilities...")


    memory_agent = create_memory_agent(
        role='medical expert',
        instruction='You are a helpful assistant that answers multiple choice questions about medical knowledge.',
        model_info=model,
        memory_dir=memory_dir,
        enable_memory=True,
        enable_rag=True,
        enable_dual_rag=False,
        enable_medical_systems=True,
        enable_medical_reflection=enable_reflection,
        enable_general_reflection=enable_reflection
    )


    session_id = memory_agent.start_session()
    print(f"[Memory System] Started session: {session_id}")


    prepared_examples = []
    if args.dataset == 'medqa':

        example_agent = BaseAgent(
            instruction='You are a helpful medical agent.',
            role='medical expert',
            model_info=model
        )

        random.shuffle(examples)
        for ie, example in enumerate(examples[:5]):
            example_record = {}
            example_question = example['question']
            choices = [f"({k}) {v}" for k, v in example['options'].items()]
            random.shuffle(choices)
            example_question += " " + ' '.join(choices)
            example_answer = f"Answer: ({example['answer_idx']}) {example['answer']}\n\n"


            example_reason = example_agent.chat(
                f"You are a helpful medical agent. Below is an example of medical knowledge question and answer. "
                f"After reviewing the below medical question and answering, can you provide 1-2 sentences of reason "
                f"that support the answer as you didn't know the answer ahead?\n\n"
                f"Question: {example_question}\n\nAnswer: {example_answer}"
            )

            example_record['question'] = example_question
            example_record['reason'] = example_reason
            example_record['answer'] = example_answer
            prepared_examples.append(example_record)


            example_content = f"Question: {example_question}\n\nAnswer: {example_answer}\n\nReason: {example_reason}"
            memory_agent.add_to_personal_memory(
                content=example_content,
                source=f"example_{ie}",
                metadata={'type': 'few_shot_example', 'dataset': args.dataset}
            )


    if prepared_examples:
        for example in prepared_examples:

            if hasattr(memory_agent, 'messages'):
                memory_agent.messages.append({"role": "user", "content": example['question']})
                memory_agent.messages.append({
                    "role": "assistant",
                    "content": example['answer'] + "\n\n" + example['reason']
                })


    final_prompt = f'''The following are multiple choice questions (with answers) about medical knowledge. Let's think step by step.

**Question:** {question}
Answer: '''


    print(f"[Memory System] Processing query with memory retrieval...")


    relevant_memories = memory_agent.memory_system.search_memories(
        query=question,
        top_k=2,
        memory_types=None
    )

    if relevant_memories:
        print(f"[Memory System] Found {len(relevant_memories)} relevant memories")
        for i, mem in enumerate(relevant_memories, 1):
            print(f"  {i}. {mem.memory_type.value}: {mem.content[:100]}...")


    rag_enhanced_response = memory_agent.chat_with_memory(
        message=final_prompt,
        use_memory=True,
        use_rag=True,
        correctness_score=0.9,
        correct_answer=correct_answer,
        medical_entities=None
    )


    final_decision = rag_enhanced_response


    summary = memory_agent.end_session()
    print(f"[Memory System] Session ended")
    print(f"[Memory System] Summary: {summary.get('summary', 'N/A') if isinstance(summary, dict) else summary}")


    stats = memory_agent.get_memory_stats()
    print(f"[Memory System] Stats:")
    print(f"  - Queries processed: {stats['usage']['queries_processed']}")
    print(f"  - Memories retrieved: {stats['usage']['memories_retrieved']}")
    print(f"  - Reflections: {stats['usage']['reflections_generated']}")

    if 'memory_system' in stats:
        print(f"  - Total memories: {stats['memory_system'].get('total_memories', 0)}")
        print(f"  - Knowledge graph nodes: {stats['memory_system'].get('knowledge_graph', {}).get('node_count', 0)}")


    response_data = {
        'decision': final_decision,
        'reflection': None,
        'correctness_score': 1.0,
        'is_correct': True,
        'session_id': session_id,
        'memory_stats': stats
    }


    if correct_answer is not None and enable_reflection:
        print(f"[Memory System] Evaluating answer correctness...")


        decision_text = str(final_decision).lower()
        is_correct = correct_answer.lower() in decision_text
        correctness_score = 1.0 if is_correct else 0.3

        response_data['correctness_score'] = correctness_score
        response_data['is_correct'] = is_correct

        print(f"[Memory System] Answer evaluation: {'Correct' if is_correct else 'Incorrect'} (score: {correctness_score})")


        if not is_correct:
            response_data['reflection'] = {
                'error': 'Separate response reflection is unavailable.',
                'triggered': False
            }


    if return_detailed:
        return response_data
    else:
        return final_decision
