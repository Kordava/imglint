"""Combine rule verdicts using the configured criticality and escalation policy."""

from typing import Dict, Any, List, Tuple
from ..models.models import RuleStatus, OverallStatus
from ..config.config import RuleWeightsConfig


class StatusAggregator:
    """Combine individual verdicts using rule criticality and escalation settings."""
    
    def __init__(self, anatomy_strict: bool = False, rule_weights: RuleWeightsConfig = None):
        if rule_weights is None:
            rule_weights = RuleWeightsConfig()
        
        self.critical_rules = rule_weights.critical_rules.copy()
        self.non_critical_rules = rule_weights.non_critical_rules.copy()
        
        if anatomy_strict:
            if 'anatomy' in self.non_critical_rules:
                self.non_critical_rules.remove('anatomy')
            if 'anatomy' not in self.critical_rules:
                self.critical_rules.append('anatomy')
        else:
            if 'anatomy' in self.critical_rules:
                self.critical_rules.remove('anatomy')
            if 'anatomy' not in self.non_critical_rules:
                self.non_critical_rules.append('anatomy')
    
    def aggregate_statuses(self, rule_results: Dict[str, Tuple[str, Dict[str, Any]]]) -> OverallStatus:
        """Combine rule verdicts into the overall validation status."""
        rule_statuses = {}
        for rule, result in rule_results.items():
            status = result[0]
            if status is None or status == "":
                rule_statuses[rule] = "Invalid"
            else:
                normalized_status = status.title() if status else "Invalid"
                if normalized_status not in ["Valid", "Invalid", "Unsure"]:
                    normalized_status = "Invalid"
                rule_statuses[rule] = normalized_status
        
        critical_statuses = [rule_statuses.get(rule, "Invalid") for rule in self.critical_rules]
        non_critical_statuses = [rule_statuses.get(rule, "Invalid") for rule in self.non_critical_rules]
        
        if self._has_invalid_critical(critical_statuses):
            return "Invalid"
        
        if self._has_unsure_critical(critical_statuses):
            return "Unsure"
        
        if self._has_invalid_non_critical(non_critical_statuses):
            return "Unsure"
        
        if self._has_unsure_non_critical(non_critical_statuses):
            return "Unsure"
        
        return "Valid"
    
    def _has_invalid_critical(self, statuses: List[str]) -> bool:
        """Check whether any critical rule returned Invalid."""
        return any(status == "Invalid" for status in statuses)
    
    def _has_unsure_critical(self, statuses: List[str]) -> bool:
        """Check whether any critical rule returned Unsure."""
        return any(status == "Unsure" for status in statuses)
    
    def _has_invalid_non_critical(self, statuses: List[str]) -> bool:
        """Check whether any noncritical rule returned Invalid."""
        return any(status == "Invalid" for status in statuses)
    
    def _has_unsure_non_critical(self, statuses: List[str]) -> bool:
        """Check whether any noncritical rule returned Unsure."""
        return any(status == "Unsure" for status in statuses)
    
    def get_aggregation_summary(self, rule_results: Dict[str, Tuple[str, Dict[str, Any]]]) -> Dict[str, Any]:
        """Summarize the overall verdict and the contributing rule statuses."""
        rule_statuses = {rule: result[0] for rule, result in rule_results.items()}
        
        critical_statuses = [rule_statuses.get(rule, "Invalid") for rule in self.critical_rules]
        non_critical_statuses = [rule_statuses.get(rule, "Invalid") for rule in self.non_critical_rules]
        
        summary = {
            'critical_rules': {
                'rules': self.critical_rules,
                'statuses': {rule: rule_statuses.get(rule, "Invalid") for rule in self.critical_rules},
                'has_invalid': self._has_invalid_critical(critical_statuses),
                'has_unsure': self._has_unsure_critical(critical_statuses)
            },
            'non_critical_rules': {
                'rules': self.non_critical_rules,
                'statuses': {rule: rule_statuses.get(rule, "Invalid") for rule in self.non_critical_rules},
                'has_invalid': self._has_invalid_non_critical(non_critical_statuses),
                'has_unsure': self._has_unsure_non_critical(non_critical_statuses)
            },
            'overall_status': self.aggregate_statuses(rule_results)
        }
        
        return summary
