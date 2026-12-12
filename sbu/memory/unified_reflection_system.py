from typing import Dict, List, Any, Optional

from sbu.paths import OUTPUT
from sbu.memory.reflection_engine import ReflectionEngine, ReflectionItem
from sbu.memory.medical_reflection_engine import MedicalQACase, create_medical_reflection_engine
from sbu.memory.memory_core import DialogueTurn, Conversation

class UnifiedReflectionSystem:


    def __init__(self,
                 storage_dir: str = str(OUTPUT / "unified_reflection"),
                 enable_medical_reflection: bool = True,
                 enable_general_reflection: bool = True):

        self.enable_medical = enable_medical_reflection
        self.enable_general = enable_general_reflection


        if enable_general_reflection:
            self.general_engine = ReflectionEngine()
        else:
            self.general_engine = None

        if enable_medical_reflection:
            self.medical_engine = create_medical_reflection_engine(
                storage_dir=f"{storage_dir}/medical"
            )
        else:
            self.medical_engine = None

    def trigger_reflection(self,
                          turn: DialogueTurn,
                          context: Optional[Conversation] = None,
                          feedback: Optional[str] = None,
                          domain: str = "general",
                          reasoning_chain: Optional[str] = None,
                          predicted_answer: Optional[str] = None,
                          correct_answer: Optional[str] = None,
                          medical_entities: Optional[List[str]] = None) -> Dict[str, Any]:


        results = {
            'general_reflection': None,
            'medical_reflection': None,
            'unified_insights': [],
            'recommendation': None
        }


        is_medical_domain = (
            domain == "medical" or
            self._is_medical_query(turn.query) or
            (medical_entities and len(medical_entities) > 0)
        )

        print(f"[Unified Reflection] Domain detected: {'medical' if is_medical_domain else 'general'}")


        if self.enable_general and self.general_engine:
            try:
                general_reflection = self.general_engine.generate_reflection(
                    turn=turn,
                    context=context,
                    feedback=feedback
                )
                results['general_reflection'] = {
                    'reflection_id': general_reflection.id,
                    'type': general_reflection.reflection_type.value,
                    'issue': general_reflection.issue,
                    'insight': general_reflection.insight,
                    'severity': 'high' if turn.correctness_score < 0.3 else 'medium' if turn.correctness_score < 0.7 else 'low'
                }
                print(f"[Unified Reflection] General reflection completed: {general_reflection.reflection_type.value}")

            except Exception as e:
                print(f"[Unified Reflection] General reflection failed: {e}")


        if (is_medical_domain and
            self.enable_medical and
            self.medical_engine and
            turn.correctness_score < 0.8 and
            predicted_answer and
            correct_answer):

            try:

                case_id = self.medical_engine.add_medical_case(
                    question=turn.query,
                    reasoning_chain=reasoning_chain or f"Reasoning for: {turn.response}",
                    predicted_answer=predicted_answer,
                    correct_answer=correct_answer,
                    medical_entities=medical_entities or []
                )

                results['medical_reflection'] = {
                    'case_id': case_id,
                    'triggered': True,
                    'domain_insights': True
                }
                print(f"[Unified Reflection] Medical reflection completed: {case_id}")

            except Exception as e:
                print(f"[Unified Reflection] Medical reflection failed: {e}")


        results['unified_insights'] = self._generate_unified_insights(results)
        results['recommendation'] = self._generate_recommendation(results, turn)

        return results

    def _is_medical_query(self, query: str) -> bool:

        medical_keywords = [
            'patient', 'diagnosis', 'treatment', 'medication', 'drug', 'disease',
            'symptom', 'therapy', 'clinical', 'medical', 'antibiotic', 'pregnancy',
            'fever', 'pain', 'infection', 'doctor', 'hospital', 'surgery',
            'blood', 'heart', 'lung', 'brain', 'cancer', 'diabetes'
        ]

        query_lower = query.lower()
        return any(keyword in query_lower for keyword in medical_keywords)

    def _generate_unified_insights(self, results: Dict[str, Any]) -> List[Dict[str, str]]:

        insights = []


        if results['general_reflection']:
            insights.append({
                'source': 'general',
                'type': results['general_reflection']['type'],
                'insight': results['general_reflection']['insight'],
                'priority': 'high' if results['general_reflection']['severity'] == 'high' else 'medium'
            })


        if results['medical_reflection'] and results['medical_reflection']['triggered']:
            insights.append({
                'source': 'medical',
                'type': 'medical_reasoning',
                'insight': 'Medical domain-specific reflection has been triggered. Check medical insights for detailed analysis.',
                'priority': 'high'
            })

        return insights

    def _generate_recommendation(self, results: Dict[str, Any], turn: DialogueTurn) -> Dict[str, Any]:

        recommendation = {
            'action_type': 'general_improvement',
            'priority': 'low',
            'specific_actions': [],
            'rationale': ''
        }


        if results['general_reflection']:
            severity = results['general_reflection']['severity']
            ref_type = results['general_reflection']['type']

            if severity == 'high':
                recommendation['priority'] = 'high'
                recommendation['specific_actions'].append(f"Address {ref_type} issues immediately")

            if ref_type == 'correctness':
                recommendation['specific_actions'].extend([
                    "Implement fact verification",
                    "Cross-reference multiple sources",
                    "Add confidence indicators"
                ])
                recommendation['rationale'] = "Low correctness score detected"


        if results['medical_reflection'] and results['medical_reflection']['triggered']:
            recommendation['action_type'] = 'medical_improvement'
            recommendation['priority'] = 'high'
            recommendation['specific_actions'].extend([
                "Review medical knowledge base",
                "Consult medical guidelines",
                "Enhance clinical reasoning",
                "Check drug safety profiles"
            ])
            recommendation['rationale'] = "Medical reasoning error detected"

        return recommendation

    def enhance_reasoning_with_insights(self,
                                      query: str,
                                      initial_reasoning: str,
                                      domain: str = "general",
                                      medical_entities: Optional[List[str]] = None) -> Dict[str, Any]:


        enhancement_result = {
            'enhanced_reasoning': initial_reasoning,
            'applied_insights': [],
            'improvement_detected': False,
            'sources': []
        }


        if (domain == "medical" or self._is_medical_query(query)) and self.medical_engine:
            try:
                medical_enhancement = self.medical_engine.apply_insights_to_reasoning(
                    question=query,
                    initial_reasoning=initial_reasoning,
                    medical_entities=medical_entities
                )

                if medical_enhancement != initial_reasoning:
                    enhancement_result['enhanced_reasoning'] = medical_enhancement
                    enhancement_result['improvement_detected'] = True
                    enhancement_result['sources'].append('medical_insights')


                    relevant_insights = self.medical_engine.get_relevant_insights(
                        query, medical_entities, top_k=3
                    )


                    for insight in relevant_insights:
                        enhancement_result['applied_insights'].append({
                            'source': 'medical',
                            'category': insight.category,
                            'content': insight.content[:100] + "...",
                            'domain': insight.medical_domain
                        })

                print(f"[Unified Reflection] Applied {len(relevant_insights)} medical insights")

            except Exception as e:
                print(f"[Unified Reflection] Medical enhancement failed: {e}")


        if self.general_engine:
            try:
                active_rules = self.general_engine.get_active_rules()


                for rule in active_rules[:3]:
                    if any(word in query.lower() for word in rule.content.lower().split()[:3]):
                        enhancement_result['applied_insights'].append({
                            'source': 'general',
                            'category': 'rule',
                            'content': rule.content,
                            'success_rate': rule.success_rate
                        })
                        enhancement_result['sources'].append('general_rules')

                if active_rules:
                    print(f"[Unified Reflection] Considered {len(active_rules)} general rules")

            except Exception as e:
                print(f"[Unified Reflection] General rule application failed: {e}")

        return enhancement_result

    def get_system_statistics(self) -> Dict[str, Any]:

        stats = {
            'general_reflection': None,
            'medical_reflection': None,
            'integration_status': {
                'general_enabled': self.enable_general,
                'medical_enabled': self.enable_medical,
                'unified_sessions': 0
            }
        }


        if self.general_engine:
            try:
                general_summary = self.general_engine.get_reflection_summary()
                stats['general_reflection'] = general_summary
            except Exception as e:
                print(f"[Unified Reflection] Failed to get general stats: {e}")


        if self.medical_engine:
            try:
                medical_stats = self.medical_engine.get_reflection_statistics()
                stats['medical_reflection'] = medical_stats
            except Exception as e:
                print(f"[Unified Reflection] Failed to get medical stats: {e}")

        return stats

    # Unlearning support methods
    def find_reflections_by_turn(self, turn_id: str) -> List[ReflectionItem]:


        reflections = []

        if not self.general_engine:
            return reflections


        for reflection in self.general_engine.reflections.values():

            if 'turn_id' in reflection.metadata and reflection.metadata['turn_id'] == turn_id:
                reflections.append(reflection)


        return reflections

    def find_cases_by_turn(self, turn_id: str) -> List[MedicalQACase]:


        cases = []

        if not self.medical_engine:
            return cases


        all_cases = self.medical_engine.failed_cases + self.medical_engine.successful_cases

        for case in all_cases:


            if turn_id in case.case_id:
                cases.append(case)

        return cases

    def filter_deleted_reflections(self, reflections: List[ReflectionItem]) -> List[ReflectionItem]:


        return [r for r in reflections if not r.based_on_deleted]

    def filter_deleted_cases(self, cases: List[MedicalQACase]) -> List[MedicalQACase]:


        return [c for c in cases if not c.based_on_deleted]

def create_unified_reflection_system(storage_dir: str = str(OUTPUT / "unified_reflection"),
                                   enable_medical: bool = True,
                                   enable_general: bool = True) -> UnifiedReflectionSystem:

    return UnifiedReflectionSystem(
        storage_dir=storage_dir,
        enable_medical_reflection=enable_medical,
        enable_general_reflection=enable_general
    )
