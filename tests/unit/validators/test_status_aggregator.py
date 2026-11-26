"""Check how rule verdicts and criticality determine the overall status."""
import pytest
from unittest.mock import Mock

from src.validators.status_aggregator import StatusAggregator
from tests.unit.conftest import TestAssertions
from tests.utils import TestUtils, TestAssertionUtils


class TestStatusAggregator:
    """Tests for status aggregator."""
    
    @pytest.fixture(autouse=True)
    def setup_aggregator(self):
        """Setup aggregator."""
        self.aggregator = StatusAggregator()
    
    def test_init(self):
        """Check initialization."""
        assert hasattr(self.aggregator, 'aggregate_statuses')
        assert callable(self.aggregator.aggregate_statuses)
    
    def test_aggregate_all_valid(self):
        """Check aggregation when every rule returns Valid."""
        rule_results = {
            'background': ("Valid", {}),
            'contrast': ("Valid", {}),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status in ["Valid", "Invalid", "Unsure"]
        assert overall_status == "Valid"
    
    def test_aggregate_with_invalid(self):
        """Check aggregation when a rule returns Invalid."""
        rule_results = {
            'background': ("Valid", {}),
            'contrast': ("Invalid", {}),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Unsure"
    
    def test_aggregate_with_unsure(self):
        """Check aggregation when a rule returns Unsure."""
        rule_results = {
            'background': ("Valid", {}),
            'contrast': ("Unsure", {}),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Unsure"
    
    def test_aggregate_mixed_statuses(self):
        """Check status aggregation: mixed statuses."""
        rule_results = {
            'background': ("Valid", {}),
            'contrast': ("Unsure", {}),
            'glare_shadows': ("Invalid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Unsure"
    
    @pytest.mark.parametrize("statuses,expected", [
        (["Invalid", "Unsure", "Unsure"], "Invalid"),
        (["Unsure", "Valid", "Valid"], "Unsure"),
        (["Valid", "Valid", "Valid"], "Valid")
    ])
    def test_aggregate_priority_order(self, statuses, expected):
        """Check status aggregation: priority order."""
        rule_results = {
            'background': (statuses[0], {}),
            'contrast': (statuses[1], {}),
            'occlusion': (statuses[2], {}),
            'glare_shadows': ("Valid", {}),
            'anatomy': ("Valid", {}),
        }

        assert self.aggregator.aggregate_statuses(rule_results) == expected
    
    def test_aggregate_empty_results(self):
        """Check aggregation when no rule results are available."""
        rule_results = {}
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Invalid"
    
    def test_aggregate_partial_results(self):
        """Check status aggregation: partial results."""
        rule_results = {
            'background': ("Valid", {}),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Unsure"
    
    def test_aggregate_with_errors(self):
        """Check status aggregation: errors."""
        rule_results = {
            'background': ("Valid", {}),
            'contrast': ("Invalid", {'error': 'Test error'}),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Unsure"
    
    def test_aggregate_with_metrics(self):
        """Check status aggregation: metrics."""
        rule_results = {
            'background': ("Valid", {'mean_L': 240.5, 'variance_L': 0.02}),
            'contrast': ("Valid", {'delta_mu_L': 0.45}),
            'glare_shadows': ("Valid", {'glare_pct': 0.02, 'shadow_pct': 0.01}),
            'occlusion': ("Valid", {'occlusion_pct': 0.01}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Valid"
    
    def test_aggregate_case_insensitive(self):
        """Check case-insensitive status aggregation."""
        rule_results = {
            'background': ("valid", {}),
            'contrast': ("INVALID", {}),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Unsure"
    
    def test_aggregate_with_none_status(self):
        """Check aggregation when a rule returns None."""
        rule_results = {
            'background': ("Valid", {}),
            'contrast': (None, {}),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Unsure"
    
    def test_aggregate_with_empty_status(self):
        """Check aggregation when a rule returns an empty status."""
        rule_results = {
            'background': ("Valid", {}),
            'contrast': ("", {}),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Unsure"
    
    def test_aggregate_with_unknown_status(self):
        """Check status aggregation: unknown status."""
        rule_results = {
            'background': ("Valid", {}),
            'contrast': ("UnknownStatus", {}),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Unsure"
    
    @pytest.mark.performance_test(timeout=1.0)
    def test_aggregate_performance(self):
        """Check status aggregation: performance."""
        rule_results = {}
        for i in range(100):
            rule_results[f'rule_{i}'] = ("Valid", {})
        
        result, execution_time = TestUtils.measure_time(
            self.aggregator.aggregate_statuses, rule_results
        )
        
        TestAssertionUtils.assert_performance_within_limits(execution_time, 1.0)
        assert result in ["Valid", "Invalid", "Unsure"]
    
    def test_aggregate_with_complex_metrics(self):
        """Check status aggregation: complex metrics."""
        rule_results = {
            'background': ("Valid", {
                'mean_L': 240.5,
                'variance_L': 0.02,
                'additional_metric': 'test_value'
            }),
            'contrast': ("Unsure", {
                'delta_mu_L': 0.25,
                'confidence': 0.8
            }),
            'glare_shadows': ("Valid", {
                'glare_pct': 0.02,
                'shadow_pct': 0.01,
                'detection_confidence': 0.9
            }),
            'occlusion': ("Valid", {
                'occlusion_pct': 0.01,
                'segmentation_quality': 'high'
            }),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Unsure"
    
    def test_aggregate_with_nested_metrics(self):
        """Check status aggregation: nested metrics."""
        rule_results = {
            'background': ("Valid", {
                'metrics': {
                    'mean_L': 240.5,
                    'variance_L': 0.02
                }
            }),
            'contrast': ("Valid", {
                'metrics': {
                    'delta_mu_L': 0.45
                }
            }),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Valid"
    
    def test_aggregate_with_mixed_data_types(self):
        """Check status aggregation: mixed data types."""
        rule_results = {
            'background': ("Valid", {
                'mean_L': 240.5,
                'variance_L': 0.02,
                'is_valid': True,
                'error_count': 0
            }),
            'contrast': ("Invalid", {
                'delta_mu_L': 0.15,
                'is_valid': False,
                'error_count': 1,
                'error_message': 'Low contrast detected'
            }),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Unsure"
    
    def test_aggregate_with_duplicate_rules(self):
        """Check status aggregation: duplicate rules."""
        rule_results = {
            'background': ("Valid", {}),
            'background_alt': ("Invalid", {}),
            'contrast': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == "Unsure"
    
    def test_aggregate_with_special_characters(self):
        """Check status aggregation: special characters."""
        rule_results = {
            'background': ("Valid", {}),
            'contrast': ("Invalid", {
                'error': 'Error with special chars: !@#$%^&*()',
                'unicode': 'Тест с кириллицей'
            }),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status in ["Valid", "Invalid", "Unsure"]
        assert overall_status == "Unsure"
    
    @pytest.mark.parametrize("status", ["Valid", "Invalid", "Unsure", "valid", "INVALID", "unsure"])
    def test_aggregate_case_insensitive_statuses(self, status):
        """Check aggregation of status values with different capitalization."""
        rule_results = {
            'background': (status, {}),
            'contrast': ("Valid", {}),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status == status.title()
    
    def test_aggregate_with_various_rule_names(self):
        """Check status aggregation: various rule names."""
        rule_results = {
            'background': ("Valid", {}),
            'contrast': ("Valid", {}),
            'glare_shadows': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        overall_status = self.aggregator.aggregate_statuses(rule_results)
        
        assert overall_status in ["Valid", "Invalid", "Unsure"]
        assert overall_status == "Valid"
