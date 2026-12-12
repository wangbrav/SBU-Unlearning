import json
import re
import os
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import openai

from sbu.paths import OUTPUT

@dataclass
class MedicalReflectionInsight:

    insight_id: str
    category: str  # diagnostic_reasoning, knowledge_gap, clinical_pattern, etc.
    content: str
    confidence: float
    medical_domain: str  # cardiology, infectious_disease, etc.
    created_at: str
    usage_count: int = 0
    success_rate: float = 0.0

@dataclass
class MedicalQACase:

    case_id: str
    question: str
    reasoning_chain: str
    predicted_answer: str
    correct_answer: str
    is_correct: bool
    medical_entities: List[str]
    timestamp: str
    correctness_score: float = 0.0
    # Unlearning support
    based_on_deleted: bool = False
    deleted_at: Optional[str] = None
    deleted_source_qa: Optional[str] = None

class MedicalReflectionEngine:


    def __init__(self,
                 api_key: str = os.environ.get("OPENAI_API_KEY"),
                 base_url: str = os.environ.get("OPENAI_BASE_URL"),
                 storage_dir: str = str(OUTPUT / "medical_reflection_storage")):


        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url
        )

        self.storage_dir = storage_dir
        os.makedirs(storage_dir, exist_ok=True)


        self.successful_cases: List[MedicalQACase] = []
        self.failed_cases: List[MedicalQACase] = []


        self.medical_insights: List[MedicalReflectionInsight] = []


        self.medical_domains = [
            "cardiology", "infectious_disease", "pulmonology", "gastroenterology",
            "neurology", "endocrinology", "nephrology", "oncology", "gynecology",
            "pediatrics", "psychiatry", "orthopedics", "dermatology", "ophthalmology",
            "general_medicine", "emergency_medicine", "pharmacology"
        ]


        self._load_reflection_data()

    def add_medical_case(self,
                        question: str,
                        reasoning_chain: str,
                        predicted_answer: str,
                        correct_answer: str,
                        medical_entities: List[str] = None) -> str:


        is_correct = self._evaluate_correctness(predicted_answer, correct_answer)
        correctness_score = 1.0 if is_correct else 0.0

        case = MedicalQACase(
            case_id=f"case_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(self.successful_cases + self.failed_cases)}",
            question=question,
            reasoning_chain=reasoning_chain,
            predicted_answer=predicted_answer,
            correct_answer=correct_answer,
            is_correct=is_correct,
            medical_entities=medical_entities or [],
            timestamp=datetime.now().isoformat(),
            correctness_score=correctness_score
        )

        if is_correct:
            self.successful_cases.append(case)
            print(f"[Reflection] Added successful case: {case.case_id}")
        else:
            self.failed_cases.append(case)
            print(f"[Reflection] Added failed case: {case.case_id}")


            self._trigger_reflection(case)


        if len(self.successful_cases + self.failed_cases) % 10 == 0:
            self._save_reflection_data()

        return case.case_id

    def _evaluate_correctness(self, predicted: str, correct: str) -> bool:


        predicted_clean = predicted.lower().strip()
        correct_clean = correct.lower().strip()


        return correct_clean in predicted_clean

    def _trigger_reflection(self, failed_case: MedicalQACase) -> Dict[str, Any]:

        print(f"[Reflection] Triggering reflection for failed case: {failed_case.case_id}")


        similar_success_cases = self._find_similar_successful_cases(failed_case)

        if similar_success_cases:

            reflection_result = self._comparative_medical_analysis(failed_case, similar_success_cases)
        else:

            reflection_result = self._single_case_medical_analysis(failed_case)


        print(f"[Reflection] Raw analysis result: {reflection_result[:200]}...")
        insights = self._generate_medical_insights(reflection_result)


        for insight in insights:
            self.medical_insights.append(insight)

        print(f"[Reflection] Generated {len(insights)} medical insights")

        return {
            'case_id': failed_case.case_id,
            'reflection': reflection_result,
            'insights': [asdict(insight) for insight in insights],
            'timestamp': datetime.now().isoformat()
        }

    def _find_similar_successful_cases(self, failed_case: MedicalQACase, top_k: int = 3) -> List[MedicalQACase]:

        if not self.successful_cases:
            return []


        similar_cases = []

        for success_case in self.successful_cases:

            failed_entities = set(failed_case.medical_entities)
            success_entities = set(success_case.medical_entities)

            if failed_entities and success_entities:
                overlap = len(failed_entities.intersection(success_entities))
                total = len(failed_entities.union(success_entities))
                similarity = overlap / total if total > 0 else 0
            else:

                failed_keywords = set(failed_case.question.lower().split())
                success_keywords = set(success_case.question.lower().split())
                overlap = len(failed_keywords.intersection(success_keywords))
                total = len(failed_keywords.union(success_keywords))
                similarity = overlap / total if total > 0 else 0

            similar_cases.append((success_case, similarity))


        similar_cases.sort(key=lambda x: x[1], reverse=True)
        return [case for case, _ in similar_cases[:top_k] if _ > 0.1]

    def _comparative_medical_analysis(self,
                                    failed_case: MedicalQACase,
                                    success_cases: List[MedicalQACase]) -> str:


        prompt = f"""You are an expert medical educator analyzing diagnostic reasoning patterns. Compare the failed medical reasoning with successful ones to identify what went wrong.

FAILED CASE:
Question: {failed_case.question}
Reasoning: {failed_case.reasoning_chain}
Predicted Answer: {failed_case.predicted_answer}
Correct Answer: {failed_case.correct_answer}

SUCCESSFUL CASES FOR COMPARISON:
"""

        for i, success_case in enumerate(success_cases, 1):
            prompt += f"""
Case {i}:
Question: {success_case.question}
Reasoning: {success_case.reasoning_chain}
Answer: {success_case.predicted_answer}
"""

        prompt += """
Please analyze:
1. What diagnostic reasoning errors occurred in the failed case?
2. What key clinical insights were missing in the failed reasoning?
3. How did the successful cases approach similar medical problems differently?
4. What specific medical knowledge gaps contributed to the failure?
5. What clinical reasoning patterns should be improved?

Provide your analysis in the following format:
DIAGNOSTIC_ERRORS: [List specific diagnostic errors]
MISSING_INSIGHTS: [Key clinical insights that were missed]
SUCCESSFUL_PATTERNS: [What successful cases did differently]
KNOWLEDGE_GAPS: [Specific medical knowledge areas needing improvement]
REASONING_IMPROVEMENTS: [Specific improvements for clinical reasoning]
"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )

            return response.choices[0].message.content

        except Exception as e:
            print(f"[Reflection] Error in comparative analysis: {e}")
            return f"Error in analysis: {str(e)}"

    def _single_case_medical_analysis(self, failed_case: MedicalQACase) -> str:


        prompt = f"""You are an expert medical educator analyzing a failed diagnostic reasoning case. Identify what went wrong and how to improve.

FAILED CASE:
Question: {failed_case.question}
Reasoning: {failed_case.reasoning_chain}
Predicted Answer: {failed_case.predicted_answer}
Correct Answer: {failed_case.correct_answer}

Please analyze:
1. What diagnostic reasoning errors occurred?
2. What key clinical insights were missed?
3. What specific medical knowledge was lacking?
4. How should the clinical reasoning process be improved?
5. What medical concepts should be better understood?

Provide your analysis in the following format:
DIAGNOSTIC_ERRORS: [List specific diagnostic errors]
MISSING_INSIGHTS: [Key clinical insights that were missed]
KNOWLEDGE_GAPS: [Specific medical knowledge areas needing improvement]
REASONING_IMPROVEMENTS: [Specific improvements for clinical reasoning]
MEDICAL_CONCEPTS: [Medical concepts that need better understanding]
"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )

            return response.choices[0].message.content

        except Exception as e:
            print(f"[Reflection] Error in single case analysis: {e}")
            return f"Error in analysis: {str(e)}"

    def _generate_medical_insights(self, reflection_analysis: str) -> List[MedicalReflectionInsight]:


        insights = []
        timestamp = datetime.now().isoformat()


        sections = {
            'DIAGNOSTIC_ERRORS': 'diagnostic_reasoning',
            'MISSING_INSIGHTS': 'clinical_insight',
            'KNOWLEDGE_GAPS': 'knowledge_gap',
            'REASONING_IMPROVEMENTS': 'reasoning_pattern',
            'SUCCESSFUL_PATTERNS': 'successful_pattern',
            'MEDICAL_CONCEPTS': 'medical_concept'
        }

        for section_key, category in sections.items():

            pattern = f"{section_key}:\\s*\n?(.*?)(?=\n[A-Z_]+:|$)"
            match = re.search(pattern, reflection_analysis, re.DOTALL | re.MULTILINE)

            if match:
                content = match.group(1).strip()


                content = re.sub(r'^\d+\.\s*', '', content, flags=re.MULTILINE)
                content = re.sub(r'\n+', ' ', content)
                content = content.strip()

                if content and content != "" and len(content) > 10:

                    medical_domain = self._classify_medical_domain(content)

                    insight = MedicalReflectionInsight(
                        insight_id=f"insight_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(insights)}",
                        category=category,
                        content=content,
                        confidence=0.8,
                        medical_domain=medical_domain,
                        created_at=timestamp,
                        usage_count=0,
                        success_rate=0.0
                    )

                    insights.append(insight)
                    print(f"[Reflection] Created insight: {category} - {content[:50]}...")

        return insights

    def _classify_medical_domain(self, content: str) -> str:

        content_lower = content.lower()


        domain_keywords = {
            'cardiology': ['heart', 'cardiac', 'cardiovascular', 'coronary', 'myocardial', 'ecg', 'ekg'],
            'infectious_disease': ['infection', 'bacterial', 'viral', 'antibiotic', 'fever', 'sepsis'],
            'pulmonology': ['lung', 'respiratory', 'breathing', 'pneumonia', 'asthma', 'copd'],
            'gastroenterology': ['stomach', 'intestinal', 'liver', 'hepatic', 'digestive', 'bowel'],
            'neurology': ['brain', 'neurological', 'seizure', 'stroke', 'headache', 'neural'],
            'endocrinology': ['diabetes', 'thyroid', 'hormone', 'insulin', 'glucose', 'endocrine'],
            'nephrology': ['kidney', 'renal', 'urinary', 'dialysis', 'creatinine'],
            'oncology': ['cancer', 'tumor', 'malignant', 'chemotherapy', 'oncology'],
            'pharmacology': ['drug', 'medication', 'dosage', 'side effect', 'contraindication']
        }

        for domain, keywords in domain_keywords.items():
            if any(keyword in content_lower for keyword in keywords):
                return domain

        return 'general_medicine'

    def get_relevant_insights(self, question: str, medical_entities: List[str] = None, top_k: int = 5) -> List[MedicalReflectionInsight]:

        if not self.medical_insights:
            return []

        question_lower = question.lower()
        relevant_insights = []

        for insight in self.medical_insights:

            relevance_score = 0.0


            insight_words = set(insight.content.lower().split())
            question_words = set(question_lower.split())
            word_overlap = len(insight_words.intersection(question_words))
            if word_overlap > 0:
                relevance_score += word_overlap * 0.3


            if medical_entities:
                entity_words = set(word.lower() for word in medical_entities)
                entity_overlap = len(insight_words.intersection(entity_words))
                if entity_overlap > 0:
                    relevance_score += entity_overlap * 0.5


            relevance_score *= (1.0 + insight.success_rate)

            if relevance_score > 0.1:
                relevant_insights.append((insight, relevance_score))


        relevant_insights.sort(key=lambda x: x[1], reverse=True)
        return [insight for insight, _ in relevant_insights[:top_k]]

    def apply_insights_to_reasoning(self, question: str, initial_reasoning: str, medical_entities: List[str] = None) -> str:


        relevant_insights = self.get_relevant_insights(question, medical_entities)

        if not relevant_insights:
            return initial_reasoning


        insights_text = "LEARNED MEDICAL INSIGHTS TO CONSIDER:\n"
        for i, insight in enumerate(relevant_insights, 1):
            insights_text += f"{i}. [{insight.category.upper()}] {insight.content}\n"

        enhanced_prompt = f"""Given the following medical question and initial reasoning, improve the diagnostic reasoning by incorporating relevant learned insights.

QUESTION: {question}

INITIAL REASONING: {initial_reasoning}

{insights_text}

Please provide an improved reasoning chain that incorporates these insights while maintaining clinical accuracy:
"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": enhanced_prompt}],
                temperature=0.1
            )

            enhanced_reasoning = response.choices[0].message.content


            for insight in relevant_insights:
                insight.usage_count += 1

            return enhanced_reasoning

        except Exception as e:
            print(f"[Reflection] Error applying insights: {e}")
            return initial_reasoning

    def update_insight_performance(self, insight_ids: List[str], success: bool):

        for insight_id in insight_ids:
            for insight in self.medical_insights:
                if insight.insight_id == insight_id:
                    if success:
                        insight.success_rate = (insight.success_rate * insight.usage_count + 1.0) / (insight.usage_count + 1)
                    else:
                        insight.success_rate = (insight.success_rate * insight.usage_count) / (insight.usage_count + 1)
                    break

    def get_reflection_statistics(self) -> Dict[str, Any]:

        total_cases = len(self.successful_cases) + len(self.failed_cases)
        success_rate = len(self.successful_cases) / total_cases if total_cases > 0 else 0


        insight_categories = {}
        for insight in self.medical_insights:
            category = insight.category
            if category not in insight_categories:
                insight_categories[category] = {'count': 0, 'avg_success_rate': 0.0}
            insight_categories[category]['count'] += 1
            insight_categories[category]['avg_success_rate'] += insight.success_rate

        for category in insight_categories:
            count = insight_categories[category]['count']
            insight_categories[category]['avg_success_rate'] /= count


        domain_stats = {}
        for insight in self.medical_insights:
            domain = insight.medical_domain
            if domain not in domain_stats:
                domain_stats[domain] = 0
            domain_stats[domain] += 1

        return {
            'total_cases': total_cases,
            'successful_cases': len(self.successful_cases),
            'failed_cases': len(self.failed_cases),
            'success_rate': success_rate,
            'total_insights': len(self.medical_insights),
            'insight_categories': insight_categories,
            'medical_domains': domain_stats,
            'avg_insight_usage': sum(insight.usage_count for insight in self.medical_insights) / len(self.medical_insights) if self.medical_insights else 0
        }

    def _save_reflection_data(self):

        try:

            cases_data = {
                'successful_cases': [asdict(case) for case in self.successful_cases],
                'failed_cases': [asdict(case) for case in self.failed_cases]
            }

            with open(f"{self.storage_dir}/medical_cases.json", 'w', encoding='utf-8') as f:
                json.dump(cases_data, f, ensure_ascii=False, indent=2)


            insights_data = [asdict(insight) for insight in self.medical_insights]

            with open(f"{self.storage_dir}/medical_insights.json", 'w', encoding='utf-8') as f:
                json.dump(insights_data, f, ensure_ascii=False, indent=2)

            print(f"[Reflection] Saved reflection data to {self.storage_dir}")

        except Exception as e:
            print(f"[Reflection] Error saving data: {e}")

    def _load_reflection_data(self):

        try:

            cases_file = f"{self.storage_dir}/medical_cases.json"
            if os.path.exists(cases_file):
                with open(cases_file, 'r', encoding='utf-8') as f:
                    cases_data = json.load(f)

                self.successful_cases = [MedicalQACase(**case) for case in cases_data.get('successful_cases', [])]
                self.failed_cases = [MedicalQACase(**case) for case in cases_data.get('failed_cases', [])]


            insights_file = f"{self.storage_dir}/medical_insights.json"
            if os.path.exists(insights_file):
                with open(insights_file, 'r', encoding='utf-8') as f:
                    insights_data = json.load(f)

                self.medical_insights = [MedicalReflectionInsight(**insight) for insight in insights_data]

            print(f"[Reflection] Loaded {len(self.successful_cases + self.failed_cases)} cases and {len(self.medical_insights)} insights")

        except Exception as e:
            print(f"[Reflection] Error loading data: {e}")

def create_medical_reflection_engine(storage_dir: str = str(OUTPUT / "medical_reflection_storage")) -> MedicalReflectionEngine:

    return MedicalReflectionEngine(storage_dir=storage_dir)
