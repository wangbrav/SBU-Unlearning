import os

from typing import Dict, List, Any

from sbu.paths import OUTPUT
from sbu.memory.knowledge_graph import MedicalAriGraph
from sbu.memory.abstraction_engine import MedicalQAAbstractionEngine
from sbu.memory.medical_reflection_engine import create_medical_reflection_engine
from sbu.memory.memory_core import DialogueTurn


class MedicalKnowledgeCoordinator:


    def __init__(self,
                 model_name: str = "gpt-4o-mini",
                 storage_dir: str = str(OUTPUT / "medical_knowledge"),
                 enable_reflection: bool = True):


        self.arigraph = MedicalAriGraph(
            model_name=model_name,
            storage_dir=f"{storage_dir}/arigraph"
        )

        self.abstraction_engine = MedicalQAAbstractionEngine(
            model_name=model_name,
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENAI_BASE_URL")
        )


        self.enable_reflection = enable_reflection
        if enable_reflection:
            self.reflection_engine = create_medical_reflection_engine(
                storage_dir=f"{storage_dir}/reflection"
            )
        else:
            self.reflection_engine = None

    def process_medical_qa(self, qa_case: Dict[str, Any], correctness_score: float = 1.0, predicted_answer: str = None, reasoning_chain: str = None) -> Dict[str, Any]:


        results = {}


        print("[Coordinator] Extracting medical triplets...")
        triplets = self.arigraph.extract_medical_triplets_from_qa(qa_case)
        results['triplets'] = triplets


        medical_entities = []
        for triplet in triplets:
            medical_entities.extend([triplet.subject, triplet.object])
        medical_entities = list(set(medical_entities))


        self.arigraph.add_triplets(triplets)


        print("[Coordinator] Performing deep medical analysis...")


        from datetime import datetime
        turn = DialogueTurn(
            query=qa_case['question'],
            response=f"Answer: {qa_case.get('answer', predicted_answer or 'Unknown')}",
            timestamp=datetime.now(),
            correctness_score=correctness_score
        )


        l1_abstraction = self.abstraction_engine.abstract_dialogue_turn(turn)
        results['l1_analysis'] = l1_abstraction


        abstraction_summary = l1_abstraction['content']
        self.arigraph.add_episodic_memory(
            qa_case=qa_case,
            extracted_triplets=triplets,
            abstraction_summary=abstraction_summary
        )


        if self.enable_reflection and self.reflection_engine:

            needs_reflection = correctness_score < 0.8

            if needs_reflection and predicted_answer and reasoning_chain:
                print("[Coordinator] Triggering medical reflection due to low correctness...")


                case_id = self.reflection_engine.add_medical_case(
                    question=qa_case['question'],
                    reasoning_chain=reasoning_chain,
                    predicted_answer=predicted_answer,
                    correct_answer=qa_case.get('answer', 'Unknown'),
                    medical_entities=medical_entities
                )

                results['reflection'] = {
                    'triggered': True,
                    'case_id': case_id,
                    'correctness_score': correctness_score
                }


                reflection_stats = self.reflection_engine.get_reflection_statistics()
                results['reflection']['stats'] = reflection_stats

            elif self.reflection_engine and correctness_score >= 0.8:

                case_id = self.reflection_engine.add_medical_case(
                    question=qa_case['question'],
                    reasoning_chain=reasoning_chain or "Successful reasoning (details not provided)",
                    predicted_answer=predicted_answer or qa_case.get('answer', 'Unknown'),
                    correct_answer=qa_case.get('answer', 'Unknown'),
                    medical_entities=medical_entities
                )

                results['reflection'] = {
                    'triggered': False,
                    'case_id': case_id,
                    'correctness_score': correctness_score,
                    'status': 'success_recorded'
                }


        qa_count = self.abstraction_engine.get_qa_count()
        pending_counts = self.abstraction_engine.get_pending_analyses_count()

        results['abstraction_triggers'] = {
            'qa_count': qa_count,
            'l2_pending': pending_counts['l2_pending'],
            'l3_pending': pending_counts['l3_pending']
        }

        print(f"[Coordinator] Processed QA #{qa_count}")
        print(f"  - Extracted {len(triplets)} triplets")
        print(f"  - Medical entities: {len(medical_entities)}")
        print(f"  - L2 analysis in {5 - pending_counts['l2_pending']} QAs")
        print(f"  - L3 analysis in {15 - pending_counts['l3_pending']} QAs")

        if self.enable_reflection and 'reflection' in results:
            print(f"  - Reflection: {results['reflection']['status'] if 'status' in results['reflection'] else 'triggered' if results['reflection']['triggered'] else 'not triggered'}")

        return results

    def search_medical_knowledge(self, query: str, top_k: int = 5) -> Dict[str, Any]:


        results = {}


        print("[Coordinator] Searching knowledge graph...")
        graph_results = self.arigraph.hybrid_medical_search(query, top_k)
        results['graph_search'] = graph_results


        abstraction_stats = self.abstraction_engine.get_abstraction_stats()
        results['learning_patterns'] = abstraction_stats


        if abstraction_stats['pending_l2_analyses'] >= 3:
            print("[Coordinator] Triggering pending L2 analysis...")
            pending_analyses = self.abstraction_engine.force_pending_analyses()
            results['triggered_analyses'] = pending_analyses

        return results

    def enhance_reasoning_with_reflection(self, question: str, initial_reasoning: str, medical_entities: List[str] = None) -> Dict[str, Any]:


        if not self.enable_reflection or not self.reflection_engine:
            return {
                'enhanced_reasoning': initial_reasoning,
                'applied_insights': [],
                'reflection_available': False
            }

        print("[Coordinator] Enhancing reasoning with learned insights...")


        relevant_insights = self.reflection_engine.get_relevant_insights(
            question=question,
            medical_entities=medical_entities,
            top_k=5
        )

        if not relevant_insights:
            return {
                'enhanced_reasoning': initial_reasoning,
                'applied_insights': [],
                'reflection_available': True,
                'insights_found': False
            }


        enhanced_reasoning = self.reflection_engine.apply_insights_to_reasoning(
            question=question,
            initial_reasoning=initial_reasoning,
            medical_entities=medical_entities
        )

        print(f"[Coordinator] Applied {len(relevant_insights)} reflection insights")

        return {
            'enhanced_reasoning': enhanced_reasoning,
            'applied_insights': [
                {
                    'insight_id': insight.insight_id,
                    'category': insight.category,
                    'content': insight.content,
                    'medical_domain': insight.medical_domain,
                    'success_rate': insight.success_rate
                }
                for insight in relevant_insights
            ],
            'reflection_available': True,
            'insights_found': True,
            'improvement_detected': enhanced_reasoning != initial_reasoning
        }

    def update_reflection_feedback(self, insight_ids: List[str], success: bool):


        if self.enable_reflection and self.reflection_engine:
            self.reflection_engine.update_insight_performance(insight_ids, success)
            print(f"[Coordinator] Updated feedback for {len(insight_ids)} insights: {'success' if success else 'failure'}")

    def get_system_overview(self) -> Dict[str, Any]:

        overview = {
            'arigraph_stats': self.arigraph.get_statistics(),
            'abstraction_stats': self.abstraction_engine.get_abstraction_stats(),
            'integration_status': {
                'triplets_stored': len(self.arigraph.medical_triplets),
                'cases_analyzed': len(self.arigraph.episodic_cases),
                'abstractions_generated': self.abstraction_engine.get_qa_count(),
                'reflection_enabled': self.enable_reflection
            }
        }


        if self.enable_reflection and self.reflection_engine:
            overview['reflection_stats'] = self.reflection_engine.get_reflection_statistics()
        else:
            overview['reflection_stats'] = None

        return overview

    def export_all_knowledge(self, export_dir: str = str(OUTPUT / "medical_knowledge_export")):

        os.makedirs(export_dir, exist_ok=True)


        self.arigraph.export_to_json(f"{export_dir}/arigraph_knowledge.json")


        abstraction_data = self.abstraction_engine.get_abstraction_stats()


        import json
        with open(f"{export_dir}/abstraction_stats.json", 'w', encoding='utf-8') as f:
            json.dump(abstraction_data, f, ensure_ascii=False, indent=2)


        overview = self.get_system_overview()
        with open(f"{export_dir}/system_overview.json", 'w', encoding='utf-8') as f:
            json.dump(overview, f, ensure_ascii=False, indent=2)

        return {
            'arigraph_export': f"{export_dir}/arigraph_knowledge.json",
            'abstraction_stats': f"{export_dir}/abstraction_stats.json",
            'system_overview': f"{export_dir}/system_overview.json"
        }


def create_medical_knowledge_coordinator(model_name: str = "gpt-4o-mini",
                                       storage_dir: str = str(OUTPUT / "medical_knowledge"),
                                       enable_reflection: bool = True) -> MedicalKnowledgeCoordinator:

    return MedicalKnowledgeCoordinator(
        model_name=model_name,
        storage_dir=storage_dir,
        enable_reflection=enable_reflection
    )
