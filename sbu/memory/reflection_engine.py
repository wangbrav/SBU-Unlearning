import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass, field, asdict
from enum import Enum
from sbu.memory.memory_core import DialogueTurn, Conversation


class ReflectionType(Enum):

    CORRECTNESS = "correctness"
    RELEVANCE = "relevance"
    COMPLETENESS = "completeness"
    CONSISTENCY = "consistency"
    EFFICIENCY = "efficiency"


@dataclass
class ReflectionItem:

    id: str
    reflection_type: ReflectionType
    timestamp: datetime
    trigger: str
    issue: str
    insight: str
    action_plan: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)
    applied: bool = False
    effectiveness: float = 0.0
    # Unlearning support
    based_on_deleted: bool = False
    deleted_at: Optional[datetime] = None
    deleted_source_qa: Optional[str] = None

    def to_dict(self) -> Dict:
        data = asdict(self)
        data['reflection_type'] = self.reflection_type.value
        data['timestamp'] = self.timestamp.isoformat()
        # Serialize the deletion timestamp.
        if self.deleted_at:
            data['deleted_at'] = self.deleted_at.isoformat()
        return data


@dataclass
class Rule:

    id: str
    content: str
    source_reflections: List[str]
    confidence: float
    usage_count: int = 0
    success_count: int = 0
    created_at: datetime = field(default_factory=datetime.now)
    last_updated: datetime = field(default_factory=datetime.now)
    active: bool = True

    @property
    def success_rate(self) -> float:

        if self.usage_count == 0:
            return 0.0
        return self.success_count / self.usage_count

    def update_usage(self, success: bool):

        self.usage_count += 1
        if success:
            self.success_count += 1
        self.last_updated = datetime.now()


class ReflectionEngine:


    def __init__(self):
        self.reflections: Dict[str, ReflectionItem] = {}
        self.rules: Dict[str, Rule] = {}
        self.reflection_history: List[ReflectionItem] = []


        self.patterns = {
            'repeated_errors': [],
            'user_corrections': [],
            'low_confidence': [],
            'contradictions': []
        }


        self.metrics = {
            'total_reflections': 0,
            'applied_reflections': 0,
            'effective_reflections': 0,
            'extracted_rules': 0,
            'active_rules': 0
        }

    def generate_reflection(self,
                           turn: DialogueTurn,
                           context: Optional[Conversation] = None,
                           feedback: Optional[str] = None) -> ReflectionItem:


        reflection_id = f"ref_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(self.reflections)}"


        analysis = self._analyze_turn(turn, context)


        reflection_type = self._determine_reflection_type(analysis, feedback)


        insight = self._generate_insight(analysis, reflection_type, feedback)


        action_plan = self._create_action_plan(insight, reflection_type)

        reflection = ReflectionItem(
            id=reflection_id,
            reflection_type=reflection_type,
            timestamp=datetime.now(),
            trigger=analysis['trigger'],
            issue=analysis['issue'],
            insight=insight,
            action_plan=action_plan,
            metadata={
                'query': turn.query,
                'response': turn.response,
                'correctness_score': turn.correctness_score,
                'feedback': feedback
            }
        )


        self.reflections[reflection_id] = reflection
        self.reflection_history.append(reflection)
        self.metrics['total_reflections'] += 1


        self._detect_patterns(reflection)

        return reflection

    def _analyze_turn(self, turn: DialogueTurn, context: Optional[Conversation]) -> Dict[str, Any]:

        analysis = {
            'trigger': '',
            'issue': '',
            'severity': 'low',  # low, medium, high
            'confidence': 1.0
        }


        if turn.correctness_score < 0.5:
            analysis['trigger'] = 'low_correctness'
            analysis['issue'] = f"Response has low correctness score: {turn.correctness_score:.2f}"
            analysis['severity'] = 'high' if turn.correctness_score < 0.3 else 'medium'


        elif len(turn.response) < 20:
            analysis['trigger'] = 'short_response'
            analysis['issue'] = "Response is too brief"
            analysis['severity'] = 'low'


        elif '?' in turn.query and turn.query.count('?') > 1:
            analysis['trigger'] = 'complex_query'
            analysis['issue'] = "Multiple questions in single query"
            analysis['severity'] = 'medium'


        elif context and self._check_consistency(turn, context):
            analysis['trigger'] = 'inconsistency'
            analysis['issue'] = "Response inconsistent with previous context"
            analysis['severity'] = 'high'

        else:
            analysis['trigger'] = 'general'
            analysis['issue'] = "General quality improvement needed"
            analysis['severity'] = 'low'

        return analysis

    def _determine_reflection_type(self, analysis: Dict, feedback: Optional[str]) -> ReflectionType:

        if feedback:
            feedback_lower = feedback.lower()
            if any(word in feedback_lower for word in ['wrong', 'incorrect', 'error', 'mistake']):
                return ReflectionType.CORRECTNESS
            elif any(word in feedback_lower for word in ['irrelevant', 'off-topic', 'unrelated']):
                return ReflectionType.RELEVANCE
            elif any(word in feedback_lower for word in ['incomplete', 'missing', 'more']):
                return ReflectionType.COMPLETENESS
            elif any(word in feedback_lower for word in ['contradicts', 'inconsistent']):
                return ReflectionType.CONSISTENCY


        if analysis['trigger'] == 'low_correctness':
            return ReflectionType.CORRECTNESS
        elif analysis['trigger'] == 'inconsistency':
            return ReflectionType.CONSISTENCY
        elif analysis['trigger'] == 'short_response':
            return ReflectionType.COMPLETENESS
        else:
            return ReflectionType.RELEVANCE

    def _generate_insight(self, analysis: Dict, reflection_type: ReflectionType, feedback: Optional[str]) -> str:

        insights = []


        if reflection_type == ReflectionType.CORRECTNESS:
            insights.append("Need to verify facts before responding")
            insights.append("Consider multiple sources for accuracy")
        elif reflection_type == ReflectionType.RELEVANCE:
            insights.append("Focus on addressing the specific question")
            insights.append("Avoid tangential information")
        elif reflection_type == ReflectionType.COMPLETENESS:
            insights.append("Provide more comprehensive responses")
            insights.append("Include examples and details when appropriate")
        elif reflection_type == ReflectionType.CONSISTENCY:
            insights.append("Maintain consistency with previous statements")
            insights.append("Review context before responding")
        elif reflection_type == ReflectionType.EFFICIENCY:
            insights.append("Optimize response generation process")
            insights.append("Reduce redundancy in answers")


        if feedback:
            insights.append(f"User feedback indicates: {feedback[:100]}")


        if analysis['severity'] == 'high':
            insights.append("This is a critical issue requiring immediate attention")

        return "; ".join(insights)

    def _create_action_plan(self, insight: str, reflection_type: ReflectionType) -> List[str]:

        actions = []


        actions.append("Review and update response generation parameters")


        if reflection_type == ReflectionType.CORRECTNESS:
            actions.extend([
                "Implement fact-checking mechanism",
                "Increase retrieval precision for factual queries",
                "Add confidence scoring to responses"
            ])
        elif reflection_type == ReflectionType.RELEVANCE:
            actions.extend([
                "Improve query understanding",
                "Enhance context filtering",
                "Refine response ranking algorithm"
            ])
        elif reflection_type == ReflectionType.COMPLETENESS:
            actions.extend([
                "Increase minimum response length",
                "Add detail generation module",
                "Include examples in responses"
            ])
        elif reflection_type == ReflectionType.CONSISTENCY:
            actions.extend([
                "Strengthen context tracking",
                "Implement contradiction detection",
                "Maintain conversation state"
            ])
        elif reflection_type == ReflectionType.EFFICIENCY:
            actions.extend([
                "Optimize retrieval process",
                "Cache frequent queries",
                "Reduce redundant computations"
            ])

        return actions[:4]

    def _check_consistency(self, turn: DialogueTurn, context: Conversation) -> bool:

        if not context.turns:
            return False


        current_response = turn.response.lower()

        for prev_turn in context.turns[-5:]:
            prev_response = prev_turn.response.lower()


            if self._has_contradiction(current_response, prev_response):
                return True

        return False

    def _has_contradiction(self, text1: str, text2: str) -> bool:


        contradictions = [
            ('yes', 'no'),
            ('true', 'false'),
            ('correct', 'incorrect'),
            ('right', 'wrong'),
            ('always', 'never'),
            ('all', 'none')
        ]

        for word1, word2 in contradictions:
            if (word1 in text1 and word2 in text2) or (word2 in text1 and word1 in text2):
                return True

        return False

    def _detect_patterns(self, reflection: ReflectionItem):


        similar_reflections = self._find_similar_reflections(reflection)
        if len(similar_reflections) >= 3:
            self.patterns['repeated_errors'].append({
                'pattern': 'repeated_error',
                'reflections': [r.id for r in similar_reflections],
                'detected_at': datetime.now().isoformat()
            })


        if reflection.metadata.get('feedback') and 'correct' in reflection.metadata['feedback'].lower():
            self.patterns['user_corrections'].append({
                'reflection_id': reflection.id,
                'correction': reflection.metadata['feedback']
            })


        if reflection.metadata.get('correctness_score', 1.0) < 0.5:
            self.patterns['low_confidence'].append({
                'reflection_id': reflection.id,
                'score': reflection.metadata['correctness_score']
            })

    def _find_similar_reflections(self, reflection: ReflectionItem) -> List[ReflectionItem]:

        similar = []

        for ref_id, ref in self.reflections.items():
            if ref_id == reflection.id:
                continue


            if (ref.reflection_type == reflection.reflection_type and
                ref.issue == reflection.issue):
                similar.append(ref)

        return similar

    def extract_rules(self, min_frequency: int = 3) -> List[Rule]:

        rule_candidates = {}


        for reflection in self.reflection_history:

            rule_key = f"{reflection.reflection_type.value}_{reflection.issue}"

            if rule_key not in rule_candidates:
                rule_candidates[rule_key] = {
                    'reflections': [],
                    'actions': set()
                }

            rule_candidates[rule_key]['reflections'].append(reflection.id)
            rule_candidates[rule_key]['actions'].update(reflection.action_plan)


        new_rules = []
        for rule_key, data in rule_candidates.items():
            if len(data['reflections']) >= min_frequency:
                rule_id = f"rule_{len(self.rules)}_{datetime.now().strftime('%Y%m%d')}"


                rule_content = self._generate_rule_content(rule_key, data['actions'])

                rule = Rule(
                    id=rule_id,
                    content=rule_content,
                    source_reflections=data['reflections'],
                    confidence=len(data['reflections']) / len(self.reflection_history)
                )

                self.rules[rule_id] = rule
                new_rules.append(rule)
                self.metrics['extracted_rules'] += 1

        return new_rules

    def _generate_rule_content(self, rule_key: str, actions: set) -> str:

        reflection_type, issue = rule_key.split('_', 1)

        rule_template = {
            'correctness': "When encountering {issue}, verify facts and increase accuracy checks",
            'relevance': "When {issue} is detected, focus on query relevance and context",
            'completeness': "If {issue} occurs, provide more comprehensive responses",
            'consistency': "To avoid {issue}, maintain consistency with previous statements",
            'efficiency': "For {issue}, optimize the response generation process"
        }

        base_rule = rule_template.get(reflection_type, "Handle {issue} appropriately")
        rule_content = base_rule.format(issue=issue)

        if actions:
            rule_content += f". Actions: {', '.join(list(actions)[:3])}"

        return rule_content

    def apply_reflection(self, reflection_id: str) -> Dict[str, Any]:

        if reflection_id not in self.reflections:
            return {'success': False, 'message': 'Reflection not found'}

        reflection = self.reflections[reflection_id]


        improvements = {
            'parameters': {},
            'strategies': [],
            'rules': []
        }


        if reflection.reflection_type == ReflectionType.CORRECTNESS:
            improvements['parameters']['min_confidence'] = 0.7
            improvements['parameters']['fact_check_enabled'] = True
            improvements['strategies'].append('enhanced_verification')

        elif reflection.reflection_type == ReflectionType.RELEVANCE:
            improvements['parameters']['relevance_threshold'] = 0.8
            improvements['strategies'].append('strict_relevance_filter')

        elif reflection.reflection_type == ReflectionType.COMPLETENESS:
            improvements['parameters']['min_response_length'] = 100
            improvements['parameters']['include_examples'] = True
            improvements['strategies'].append('comprehensive_response')

        elif reflection.reflection_type == ReflectionType.CONSISTENCY:
            improvements['parameters']['context_window'] = 10
            improvements['strategies'].append('consistency_check')

        elif reflection.reflection_type == ReflectionType.EFFICIENCY:
            improvements['parameters']['cache_enabled'] = True
            improvements['parameters']['batch_size'] = 5
            improvements['strategies'].append('optimized_retrieval')


        reflection.applied = True
        self.metrics['applied_reflections'] += 1

        return {
            'success': True,
            'improvements': improvements,
            'reflection_id': reflection_id
        }

    def evaluate_reflection_effectiveness(self, reflection_id: str, outcome: bool) -> float:

        if reflection_id not in self.reflections:
            return 0.0

        reflection = self.reflections[reflection_id]


        if outcome:
            reflection.effectiveness = min(1.0, reflection.effectiveness + 0.1)
            self.metrics['effective_reflections'] += 1
        else:
            reflection.effectiveness = max(0.0, reflection.effectiveness - 0.1)

        return reflection.effectiveness

    def get_active_rules(self) -> List[Rule]:

        active_rules = [rule for rule in self.rules.values() if rule.active]
        self.metrics['active_rules'] = len(active_rules)
        return active_rules

    def deactivate_ineffective_rules(self, min_success_rate: float = 0.3):

        deactivated = []

        for rule_id, rule in self.rules.items():
            if rule.usage_count >= 10 and rule.success_rate < min_success_rate:
                rule.active = False
                deactivated.append(rule_id)

        return deactivated

    def get_reflection_summary(self) -> Dict[str, Any]:

        summary = {
            'metrics': self.metrics,
            'patterns': {
                'repeated_errors': len(self.patterns['repeated_errors']),
                'user_corrections': len(self.patterns['user_corrections']),
                'low_confidence': len(self.patterns['low_confidence']),
                'contradictions': len(self.patterns['contradictions'])
            },
            'reflection_types': {},
            'recent_insights': [],
            'top_rules': []
        }


        for reflection in self.reflection_history:
            ref_type = reflection.reflection_type.value
            summary['reflection_types'][ref_type] = summary['reflection_types'].get(ref_type, 0) + 1


        for reflection in self.reflection_history[-5:]:
            summary['recent_insights'].append({
                'timestamp': reflection.timestamp.isoformat(),
                'type': reflection.reflection_type.value,
                'insight': reflection.insight
            })


        sorted_rules = sorted(
            self.rules.values(),
            key=lambda r: r.success_rate if r.usage_count > 0 else 0,
            reverse=True
        )
        for rule in sorted_rules[:5]:
            summary['top_rules'].append({
                'id': rule.id,
                'content': rule.content,
                'success_rate': rule.success_rate,
                'usage_count': rule.usage_count
            })

        return summary

    def export_reflections(self, path: str):

        data = {
            'reflections': [ref.to_dict() for ref in self.reflection_history],
            'rules': [
                {
                    'id': rule.id,
                    'content': rule.content,
                    'confidence': rule.confidence,
                    'success_rate': rule.success_rate,
                    'usage_count': rule.usage_count,
                    'active': rule.active
                }
                for rule in self.rules.values()
            ],
            'patterns': self.patterns,
            'metrics': self.metrics
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
