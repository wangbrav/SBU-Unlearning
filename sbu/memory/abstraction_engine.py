from typing import List, Dict, Any, Optional
from datetime import datetime
import hashlib
import os
import json
import re
import openai
from dataclasses import dataclass
from sbu.memory.memory_core import Memory, MemoryType, Conversation, DialogueTurn


@dataclass
class AbstractionLevel:
    level: int
    name: str
    description: str
    trigger_condition: str


class MedicalQAAbstractionEngine:

    def __init__(self, llm_client=None, model_name="gpt-4o-mini", api_key=None, base_url=None):
        if llm_client:
            self.llm_client = llm_client
        else:
            # Use provided API configuration or defaults
            api_key = api_key or os.environ.get("OPENAI_API_KEY")
            base_url = base_url or os.environ.get("OPENAI_BASE_URL")
            self.llm_client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = model_name

        self.abstraction_hierarchy = [
            AbstractionLevel(0, "raw", "Raw medical QA dialogue", "every_turn"),
            AbstractionLevel(1, "medical_qa_analysis", "Individual QA medical analysis", "every_qa"),
            AbstractionLevel(2, "batch_pattern_analysis", "Batch pattern recognition", "every_5_qa"),
            AbstractionLevel(3, "system_optimization_analysis", "Deep system optimization", "every_15_qa")
        ]

        # Abstraction counters
        self.qa_count = 0
        self.abstraction_cache = {}
        self.batch_qa_buffer = []  # Buffer for L2 analysis
        self.deep_analysis_buffer = []  # Buffer for L3 analysis

    def abstract_dialogue_turn(self, turn: DialogueTurn) -> Dict[str, Any]:
        self.qa_count += 1

        # Prepare the L1 analysis prompt
        l1_prompt = f"""
You are a medical knowledge analyst. Analyze this medical question-answer pair and provide detailed insights in JSON format.

**Question:** {turn.query}

**Answer:** {turn.response}

**Correctness Score:** {turn.correctness_score}

Please analyze and provide the following in valid JSON format:

{{
    "medical_entities": {{
        "diseases": ["list of diseases mentioned"],
        "symptoms": ["list of symptoms mentioned"],
        "treatments": ["list of treatments mentioned"],
        "medications": ["list of medications mentioned"],
        "anatomical_terms": ["list of anatomical terms"],
        "procedures": ["list of medical procedures"]
    }},
    "domain_classification": {{
        "primary_domain": "main medical specialty (e.g., cardiology, neurology)",
        "sub_domains": ["related medical areas"],
        "complexity_level": "basic/intermediate/advanced"
    }},
    "clinical_reasoning": {{
        "reasoning_type": "diagnostic/therapeutic/preventive/educational",
        "evidence_quality": "high/medium/low",
        "reasoning_steps": ["key reasoning steps identified"]
    }},
    "knowledge_gaps": {{
        "missing_information": ["what information was missing"],
        "unclear_concepts": ["concepts that need clarification"],
        "improvement_suggestions": ["specific suggestions for better response"]
    }},
    "quality_assessment": {{
        "medical_accuracy": 0.0-1.0,
        "completeness": 0.0-1.0,
        "clarity": 0.0-1.0,
        "clinical_relevance": 0.0-1.0,
        "overall_quality": 0.0-1.0
    }},
    "summary": "Brief 2-3 sentence summary of this medical QA analysis"
}}
"""

        # Get LLM analysis
        try:
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a medical knowledge analysis expert. Always respond with valid JSON only. Do not include any text before or after the JSON."},
                    {"role": "user", "content": l1_prompt}
                ],
                temperature=0.1
            )

            response_content = response.choices[0].message.content.strip()

            # Try to extract JSON if there's extra text
            if not response_content.startswith('{'):
                # Look for JSON block
                json_match = re.search(r'\{.*\}', response_content, re.DOTALL)
                if json_match:
                    response_content = json_match.group(0)
                else:
                    raise ValueError("No JSON found in response")

            analysis_result = json.loads(response_content)

        except Exception as e:
            print(f"[L1 Abstraction] LLM analysis failed: {e}")
            # Fallback analysis
            analysis_result = self._create_fallback_l1_analysis(turn)

        # Add to buffers for higher-level analysis
        qa_data = {
            'turn': turn,
            'analysis': analysis_result,
            'timestamp': turn.timestamp.isoformat(),
            'qa_number': self.qa_count
        }

        self.batch_qa_buffer.append(qa_data)
        self.deep_analysis_buffer.append(qa_data)

        return {
            'level': 1,
            'type': 'medical_qa_analysis',
            'content': analysis_result['summary'],
            'analysis': analysis_result,
            'qa_count': self.qa_count,
            'metadata': {
                'timestamp': turn.timestamp.isoformat(),
                'correctness_score': turn.correctness_score,
                'query_length': len(turn.query),
                'response_length': len(turn.response)
            }
        }

    def abstract_conversation(self, conversation: Conversation) -> Dict[str, Any]:
        results = []

        # Check if we need L2 analysis (every 5 QAs)
        if len(self.batch_qa_buffer) >= 5:
            l2_result = self.perform_l2_batch_analysis()
            if l2_result:
                results.append(l2_result)

        # Check if we need L3 analysis (every 15 QAs)
        if len(self.deep_analysis_buffer) >= 15:
            l3_result = self.perform_l3_deep_analysis()
            if l3_result:
                results.append(l3_result)

        if results:
            return {
                'level': 'mixed',
                'type': 'triggered_abstractions',
                'abstractions': results,
                'session_id': conversation.session_id
            }

        return None

    def perform_l2_batch_analysis(self) -> Optional[Dict[str, Any]]:
        if len(self.batch_qa_buffer) < 5:
            return None

        # Get the last 5 QAs
        recent_qas = self.batch_qa_buffer[-5:]
        self.batch_qa_buffer = []  # Clear buffer after analysis

        # Prepare L2 analysis prompt
        qa_summaries = []
        for i, qa_data in enumerate(recent_qas, 1):
            qa_summaries.append(f"QA {i}:")
            qa_summaries.append(f"  Question: {qa_data['turn'].query}")
            qa_summaries.append(f"  Answer: {qa_data['turn'].response}")
            qa_summaries.append(f"  Correctness: {qa_data['turn'].correctness_score}")
            qa_summaries.append(f"  Domain: {qa_data['analysis'].get('domain_classification', {}).get('primary_domain', 'unknown')}")
            qa_summaries.append("")

        l2_prompt = f"""
You are a medical education analyst. Analyze these 5 recent medical QA pairs to identify patterns, trends, and learning opportunities.

{chr(10).join(qa_summaries)}

Please provide analysis in valid JSON format:

{{
    "pattern_analysis": {{
        "dominant_domains": ["most frequent medical specialties"],
        "complexity_trend": "increasing/decreasing/stable",
        "common_reasoning_types": ["diagnostic", "therapeutic", etc.],
        "recurring_entities": ["diseases/medications that appear multiple times"]
    }},
    "performance_trends": {{
        "accuracy_trend": "improving/declining/stable",
        "average_correctness": 0.0-1.0,
        "problematic_areas": ["domains or topics with low accuracy"],
        "strong_areas": ["domains or topics with high accuracy"]
    }},
    "knowledge_patterns": {{
        "knowledge_gaps": ["consistently missing information"],
        "strength_patterns": ["areas of consistently good performance"],
        "improvement_opportunities": ["specific recommendations for improvement"]
    }},
    "clinical_insights": {{
        "case_complexity_distribution": "simple/mixed/complex",
        "educational_value": "high/medium/low",
        "learning_progression": "appropriate/too_easy/too_difficult"
    }},
    "recommendations": {{
        "focus_areas": ["areas that need more attention"],
        "training_suggestions": ["specific training recommendations"],
        "knowledge_reinforcement": ["concepts that need reinforcement"]
    }},
    "summary": "2-3 sentence summary of patterns and recommendations from this batch of 5 QAs"
}}
"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a medical education pattern analyst. Always respond with valid JSON."},
                    {"role": "user", "content": l2_prompt}
                ],
                temperature=0.2
            )

            response_content = response.choices[0].message.content.strip()

            # Try to extract JSON if there's extra text
            if not response_content.startswith('{'):
                json_match = re.search(r'\{.*\}', response_content, re.DOTALL)
                if json_match:
                    response_content = json_match.group(0)
                else:
                    raise ValueError("No JSON found in response")

            l2_analysis = json.loads(response_content)

        except Exception as e:
            print(f"[L2 Abstraction] LLM analysis failed: {e}")
            l2_analysis = self._create_fallback_l2_analysis(recent_qas)

        return {
            'level': 2,
            'type': 'batch_pattern_analysis',
            'content': l2_analysis['summary'],
            'analysis': l2_analysis,
            'qa_range': f"{recent_qas[0]['qa_number']}-{recent_qas[-1]['qa_number']}",
            'qa_count': len(recent_qas),
            'timestamp': datetime.now().isoformat()
        }

    def perform_l3_deep_analysis(self) -> Optional[Dict[str, Any]]:
        if len(self.deep_analysis_buffer) < 15:
            return None

        # Get the last 15 QAs
        recent_qas = self.deep_analysis_buffer[-15:]
        self.deep_analysis_buffer = []  # Clear buffer after analysis

        # Prepare comprehensive analysis data
        qa_data_for_analysis = []
        for i, qa_data in enumerate(recent_qas, 1):
            qa_info = {
                'qa_number': qa_data['qa_number'],
                'question': qa_data['turn'].query[:200] + "..." if len(qa_data['turn'].query) > 200 else qa_data['turn'].query,
                'correctness': qa_data['turn'].correctness_score,
                'domain': qa_data['analysis'].get('domain_classification', {}).get('primary_domain', 'unknown'),
                'complexity': qa_data['analysis'].get('domain_classification', {}).get('complexity_level', 'unknown'),
                'reasoning_type': qa_data['analysis'].get('clinical_reasoning', {}).get('reasoning_type', 'unknown'),
                'quality': qa_data['analysis'].get('quality_assessment', {}).get('overall_quality', 0.0)
            }
            qa_data_for_analysis.append(qa_info)

        # Calculate statistics
        avg_correctness = sum(qa['correctness'] for qa in qa_data_for_analysis) / len(qa_data_for_analysis)
        avg_quality = sum(qa['quality'] for qa in qa_data_for_analysis) / len(qa_data_for_analysis)

        domain_distribution = {}
        complexity_distribution = {}
        for qa in qa_data_for_analysis:
            domain = qa['domain']
            complexity = qa['complexity']
            domain_distribution[domain] = domain_distribution.get(domain, 0) + 1
            complexity_distribution[complexity] = complexity_distribution.get(complexity, 0) + 1

        l3_prompt = f"""
You are a senior medical AI system analyst. Perform deep analysis of this medical QA system's performance over 15 recent interactions.

PERFORMANCE METRICS:
- Average Correctness: {avg_correctness:.3f}
- Average Quality: {avg_quality:.3f}
- Domain Distribution: {domain_distribution}
- Complexity Distribution: {complexity_distribution}

DETAILED QA DATA:
{json.dumps(qa_data_for_analysis, indent=2)}

Please provide comprehensive system optimization analysis in valid JSON format:

{{
    "system_diagnostics": {{
        "overall_health_score": 0.0-1.0,
        "accuracy_assessment": "excellent/good/needs_improvement/critical",
        "consistency_evaluation": "highly_consistent/moderately_consistent/inconsistent",
        "knowledge_coverage": "comprehensive/adequate/limited/inadequate"
    }},
    "performance_analysis": {{
        "diagnostic_accuracy_by_domain": {{"domain": "accuracy_score"}},
        "complexity_handling": {{"basic": 0.0-1.0, "intermediate": 0.0-1.0, "advanced": 0.0-1.0}},
        "reasoning_quality_by_type": {{"diagnostic": 0.0-1.0, "therapeutic": 0.0-1.0}},
        "error_patterns": ["specific types of errors observed"],
        "success_patterns": ["what the system does well"]
    }},
    "system_optimization": {{
        "critical_improvements": ["immediate actions needed"],
        "knowledge_base_gaps": ["areas where knowledge is insufficient"],
        "reasoning_improvements": ["how to improve clinical reasoning"],
        "training_priorities": ["focus areas for system improvement"]
    }},
    "quality_metrics": {{
        "information_completeness": 0.0-1.0,
        "clinical_relevance": 0.0-1.0,
        "evidence_grounding": 0.0-1.0,
        "safety_considerations": 0.0-1.0
    }},
    "strategic_recommendations": {{
        "short_term_actions": ["immediate improvements (1-2 weeks)"],
        "medium_term_goals": ["development goals (1-3 months)"],
        "long_term_vision": ["strategic improvements (3+ months)"],
        "resource_requirements": ["what resources are needed"]
    }},
    "diagnostic_insights": {{
        "when_system_excels": ["conditions where system performs best"],
        "when_system_struggles": ["conditions where system has difficulties"],
        "improvement_opportunities": ["specific improvement opportunities"],
        "risk_mitigation": ["how to reduce diagnostic errors"]
    }},
    "summary": "3-4 sentence executive summary of system status and key recommendations"
}}
"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a senior medical AI system analyst providing strategic optimization insights. Always respond with valid JSON."},
                    {"role": "user", "content": l3_prompt}
                ],
                temperature=0.1
            )

            response_content = response.choices[0].message.content.strip()

            # Try to extract JSON if there's extra text
            if not response_content.startswith('{'):
                json_match = re.search(r'\{.*\}', response_content, re.DOTALL)
                if json_match:
                    response_content = json_match.group(0)
                else:
                    raise ValueError("No JSON found in response")

            l3_analysis = json.loads(response_content)

        except Exception as e:
            print(f"[L3 Abstraction] LLM analysis failed: {e}")
            l3_analysis = self._create_fallback_l3_analysis(recent_qas, avg_correctness, avg_quality)

        return {
            'level': 3,
            'type': 'system_optimization_analysis',
            'content': l3_analysis['summary'],
            'analysis': l3_analysis,
            'qa_range': f"{recent_qas[0]['qa_number']}-{recent_qas[-1]['qa_number']}",
            'qa_count': len(recent_qas),
            'performance_metrics': {
                'avg_correctness': avg_correctness,
                'avg_quality': avg_quality,
                'domain_distribution': domain_distribution,
                'complexity_distribution': complexity_distribution
            },
            'timestamp': datetime.now().isoformat()
        }

    def abstract_multiple_conversations(self, conversations: List[Conversation]) -> List[Dict[str, Any]]:
        results = []

        # Force trigger any pending analyses
        if len(self.batch_qa_buffer) >= 5:
            l2_result = self.perform_l2_batch_analysis()
            if l2_result:
                results.append(l2_result)

        if len(self.deep_analysis_buffer) >= 15:
            l3_result = self.perform_l3_deep_analysis()
            if l3_result:
                results.append(l3_result)

        return results

    def _create_fallback_l1_analysis(self, turn: DialogueTurn) -> Dict[str, Any]:
        return {
            "medical_entities": {
                "diseases": [],
                "symptoms": [],
                "treatments": [],
                "medications": [],
                "anatomical_terms": [],
                "procedures": []
            },
            "domain_classification": {
                "primary_domain": "general",
                "sub_domains": [],
                "complexity_level": "unknown"
            },
            "clinical_reasoning": {
                "reasoning_type": "unknown",
                "evidence_quality": "unknown",
                "reasoning_steps": []
            },
            "knowledge_gaps": {
                "missing_information": [],
                "unclear_concepts": [],
                "improvement_suggestions": []
            },
            "quality_assessment": {
                "medical_accuracy": turn.correctness_score,
                "completeness": 0.5,
                "clarity": 0.5,
                "clinical_relevance": 0.5,
                "overall_quality": turn.correctness_score
            },
            "summary": f"Fallback analysis - correctness: {turn.correctness_score}"
        }

    def _create_fallback_l2_analysis(self, recent_qas: List[Dict]) -> Dict[str, Any]:
        avg_correctness = sum(qa['turn'].correctness_score for qa in recent_qas) / len(recent_qas)

        return {
            "pattern_analysis": {
                "dominant_domains": ["general"],
                "complexity_trend": "stable",
                "common_reasoning_types": ["unknown"],
                "recurring_entities": []
            },
            "performance_trends": {
                "accuracy_trend": "stable",
                "average_correctness": avg_correctness,
                "problematic_areas": [],
                "strong_areas": []
            },
            "knowledge_patterns": {
                "knowledge_gaps": [],
                "strength_patterns": [],
                "improvement_opportunities": []
            },
            "clinical_insights": {
                "case_complexity_distribution": "mixed",
                "educational_value": "medium",
                "learning_progression": "appropriate"
            },
            "recommendations": {
                "focus_areas": [],
                "training_suggestions": [],
                "knowledge_reinforcement": []
            },
            "summary": f"Fallback batch analysis - average correctness: {avg_correctness:.2f}"
        }

    def _create_fallback_l3_analysis(self, recent_qas: List[Dict], avg_correctness: float, avg_quality: float) -> Dict[str, Any]:
        return {
            "system_diagnostics": {
                "overall_health_score": avg_correctness,
                "accuracy_assessment": "needs_improvement" if avg_correctness < 0.7 else "good",
                "consistency_evaluation": "moderately_consistent",
                "knowledge_coverage": "adequate"
            },
            "performance_analysis": {
                "diagnostic_accuracy_by_domain": {"general": avg_correctness},
                "complexity_handling": {"basic": 0.7, "intermediate": 0.6, "advanced": 0.5},
                "reasoning_quality_by_type": {"diagnostic": avg_quality, "therapeutic": avg_quality},
                "error_patterns": [],
                "success_patterns": []
            },
            "system_optimization": {
                "critical_improvements": [],
                "knowledge_base_gaps": [],
                "reasoning_improvements": [],
                "training_priorities": []
            },
            "quality_metrics": {
                "information_completeness": avg_quality,
                "clinical_relevance": avg_quality,
                "evidence_grounding": avg_quality,
                "safety_considerations": 0.8
            },
            "strategic_recommendations": {
                "short_term_actions": [],
                "medium_term_goals": [],
                "long_term_vision": [],
                "resource_requirements": []
            },
            "diagnostic_insights": {
                "when_system_excels": [],
                "when_system_struggles": [],
                "improvement_opportunities": [],
                "risk_mitigation": []
            },
            "summary": f"Fallback deep analysis - system performance: {avg_correctness:.2f}"
        }

    def get_qa_count(self) -> int:
        return self.qa_count

    def get_pending_analyses_count(self) -> Dict[str, int]:
        return {
            'l2_pending': len(self.batch_qa_buffer),
            'l3_pending': len(self.deep_analysis_buffer)
        }

    def force_pending_analyses(self) -> List[Dict[str, Any]]:
        results = []

        # Force L2 if buffer has any QAs
        if self.batch_qa_buffer:
            l2_result = self.perform_l2_batch_analysis()
            if l2_result:
                results.append(l2_result)

        # Force L3 if buffer has any QAs
        if self.deep_analysis_buffer:
            l3_result = self.perform_l3_deep_analysis()
            if l3_result:
                results.append(l3_result)

        return results

    def create_abstracted_memory(self, abstraction: Dict[str, Any]) -> Memory:
        memory_id = hashlib.md5(
            f"{abstraction['type']}_{abstraction['content']}_{datetime.now().isoformat()}".encode()
        ).hexdigest()[:16]

        # Map abstraction levels to importance scores
        importance_map = {
            1: 0.4,  # Individual QA analysis
            2: 0.6,  # Batch pattern analysis
            3: 0.9   # System optimization analysis
        }

        return Memory(
            id=memory_id,
            content=abstraction['content'],
            memory_type=MemoryType.SEMANTIC,
            timestamp=datetime.now(),
            metadata=abstraction,
            importance_score=importance_map.get(abstraction['level'], 0.5),
            abstraction_level=abstraction['level']
        )

    def reset_qa_count(self) -> None:
        self.qa_count = 0
        self.batch_qa_buffer.clear()
        self.deep_analysis_buffer.clear()
        self.abstraction_cache.clear()

    def get_abstraction_stats(self) -> Dict[str, Any]:
        return {
            'total_qas_processed': self.qa_count,
            'pending_l2_analyses': len(self.batch_qa_buffer),
            'pending_l3_analyses': len(self.deep_analysis_buffer),
            'cache_size': len(self.abstraction_cache),
            'next_l2_trigger': 5 - (len(self.batch_qa_buffer) % 5),
            'next_l3_trigger': 15 - (len(self.deep_analysis_buffer) % 15)
        }


# Short name used by the memory system.
AbstractionEngine = MedicalQAAbstractionEngine
