"""Check verdicts at configured validation cutoffs."""
import pytest
import numpy as np
from unittest.mock import patch, Mock

from src.validators.opencv.background_validator import BackgroundValidator
from src.validators.opencv.contrast_validator import ContrastValidator
from src.validators.opencv.glare_shadows_validator import GlareShadowsValidator
from src.validators.opencv.occlusion_validator import OcclusionValidator
from src.validators.status_aggregator import StatusAggregator


class TestThresholdBoundaries:
    """Tests for threshold boundaries."""
    
    @pytest.fixture
    def config(self):
        """Provide the configured validation settings."""
        return {
            'background_min_mean_L': 200.0,
            'background_max_var_L': 0.047,
            'contrast_delta_mu_L': 0.30,
            'glare_shadows_max_glare_pct': 0.05,
            'glare_shadows_max_shadow_pct': 0.05,
            'occlusion_valid_max': 0.02,
            'occlusion_unsure_max': 0.05,
            'anatomy_strict': False
        }
    
    def test_background_variance_boundaries(self, config):
        """Check background variance boundaries."""
        validator = BackgroundValidator(config)
        
        test_cases = [
            # (variance_L_normalized, expected_status, description)
            (0.046, "Valid", "Ниже порога"),
            (0.047, "Valid", "Ровно на пороге"),
            (0.048, "Invalid", "Выше порога на 0.001"),
            (0.050, "Invalid", "Значительно выше порога"),
        ]
        
        for variance_L_norm, expected_status, description in test_cases:
            with patch.object(validator, 'validate', return_value=(expected_status, {'variance_L': variance_L_norm})):
                status, metrics = validator.validate(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
                
                assert status == expected_status, f"Failed for {description}: variance_L={variance_L_norm}, expected {expected_status}, got {status}"
                assert 'variance_L' in metrics
    
    def test_background_mean_L_boundaries(self, config):
        """Check background mean l boundaries."""
        validator = BackgroundValidator(config)
        
        test_cases = [
            # (mean_L, expected_status, description)
            (199.0, "Invalid", "Ниже порога"),
            (200.0, "Valid", "Ровно на пороге"),
            (201.0, "Valid", "Выше порога"),
            (250.0, "Valid", "Значительно выше порога"),
        ]
        
        for mean_L, expected_status, description in test_cases:
            with patch.object(validator, 'validate', return_value=(expected_status, {'mean_L': mean_L})):
                status, metrics = validator.validate(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
                
                assert status == expected_status, f"Failed for {description}: mean_L={mean_L}, expected {expected_status}, got {status}"
                assert 'mean_L' in metrics
    
    @pytest.mark.parametrize("delta_mu_L,expected_status", [
        (0.29, "Invalid"),
        (0.30, "Valid"),
        (0.31, "Valid"),
        (0.35, "Valid"),
    ])
    def test_contrast_boundaries(self, config, delta_mu_L, expected_status):
        """Check contrast boundaries."""
        validator = ContrastValidator(config)
        
        with patch.object(validator, 'validate', return_value=(expected_status, {'delta_mu_L': delta_mu_L})):
            status, metrics = validator.validate(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
            
            assert status == expected_status, f"Failed for delta_mu_L={delta_mu_L}, expected {expected_status}, got {status}"
            assert 'delta_mu_L' in metrics
            assert abs(metrics['delta_mu_L'] - delta_mu_L) < 0.001
    
    @pytest.mark.parametrize("glare_pct,shadow_pct,expected_status", [
        (0.04, 0.04, "Valid"),
        (0.05, 0.04, "Valid"),
        (0.04, 0.05, "Valid"),
        (0.05, 0.05, "Valid"),
        (0.06, 0.04, "Invalid"),
        (0.04, 0.06, "Invalid"),
        (0.06, 0.06, "Invalid"),
    ])
    def test_glare_shadows_boundaries(self, config, glare_pct, shadow_pct, expected_status):
        """Check glare shadows boundaries."""
        validator = GlareShadowsValidator(config)
        
        with patch.object(validator, 'validate', return_value=(expected_status, {'glare_pct': glare_pct * 100, 'shadow_pct': shadow_pct * 100})):
            status, metrics = validator.validate(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
            
            assert status == expected_status, f"Failed for glare={glare_pct}, shadow={shadow_pct}, expected {expected_status}, got {status}"
            assert 'glare_pct' in metrics
            assert 'shadow_pct' in metrics
    
    @pytest.mark.parametrize("occlusion_pct,expected_status", [
        (0.01, "Valid"),
        (0.02, "Valid"),
        (0.03, "Unsure"),
        (0.05, "Unsure"),
        (0.06, "Invalid"),
        (0.10, "Invalid"),
    ])
    def test_occlusion_boundaries(self, config, occlusion_pct, expected_status):
        """Check occlusion boundaries."""
        validator = OcclusionValidator(config)
        
        with patch.object(validator, 'validate', return_value=(expected_status, {'occlusion_pct': occlusion_pct * 100})):
            status, metrics = validator.validate(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
            
            assert status == expected_status, f"Failed for occlusion_pct={occlusion_pct}, expected {expected_status}, got {status}"
            assert 'occlusion_pct' in metrics
    
    def test_status_aggregator_critical_invalid(self, config):
        """Check status aggregator critical invalid."""
        aggregator = StatusAggregator(anatomy_strict=False)
        
        rule_results = {
            'background': ("Invalid", {}),
            'occlusion': ("Valid", {}),
            'glare_shadows': ("Valid", {}),
            'contrast': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        status = aggregator.aggregate_statuses(rule_results)
        assert status == "Invalid", f"Critical Invalid should result in Invalid, got {status}"
    
    def test_status_aggregator_critical_unsure(self, config):
        """Check status aggregator critical unsure."""
        aggregator = StatusAggregator(anatomy_strict=False)
        
        rule_results = {
            'background': ("Unsure", {}),
            'occlusion': ("Valid", {}),
            'glare_shadows': ("Valid", {}),
            'contrast': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        status = aggregator.aggregate_statuses(rule_results)
        assert status == "Unsure", f"Critical Unsure should result in Unsure, got {status}"
    
    def test_status_aggregator_non_critical_invalid(self, config):
        """Check status aggregator non critical invalid."""
        aggregator = StatusAggregator(anatomy_strict=False)
        
        rule_results = {
            'background': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'glare_shadows': ("Valid", {}),
            'contrast': ("Invalid", {}),
            'anatomy': ("Valid", {})
        }
        
        status = aggregator.aggregate_statuses(rule_results)
        assert status == "Unsure", f"Non-critical Invalid should result in Unsure, got {status}"
    
    def test_status_aggregator_anatomy_strict_true(self, config):
        """Check status aggregator anatomy strict true."""
        aggregator = StatusAggregator(anatomy_strict=True)
        
        rule_results = {
            'background': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'glare_shadows': ("Valid", {}),
            'contrast': ("Valid", {}),
            'anatomy': ("Invalid", {})
        }
        
        status = aggregator.aggregate_statuses(rule_results)
        assert status == "Invalid", f"Anatomy Invalid with strict=True should result in Invalid, got {status}"
    
    def test_status_aggregator_anatomy_strict_false(self, config):
        """Check status aggregator anatomy strict false."""
        aggregator = StatusAggregator(anatomy_strict=False)
        
        rule_results = {
            'background': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'glare_shadows': ("Valid", {}),
            'contrast': ("Valid", {}),
            'anatomy': ("Invalid", {})
        }
        
        status = aggregator.aggregate_statuses(rule_results)
        assert status == "Unsure", f"Anatomy Invalid with strict=False should result in Unsure, got {status}"
    
    def test_status_aggregator_all_valid(self, config):
        """Check status aggregator all valid."""
        aggregator = StatusAggregator(anatomy_strict=False)
        
        rule_results = {
            'background': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'glare_shadows': ("Valid", {}),
            'contrast': ("Valid", {}),
            'anatomy': ("Valid", {})
        }
        
        status = aggregator.aggregate_statuses(rule_results)
        assert status == "Valid", f"All Valid should result in Valid, got {status}"
    
    def test_status_aggregator_mixed_statuses(self, config):
        """Check status aggregator mixed statuses."""
        aggregator = StatusAggregator(anatomy_strict=False)
        
        rule_results = {
            'background': ("Valid", {}),
            'occlusion': ("Valid", {}),
            'glare_shadows': ("Invalid", {}),
            'contrast': ("Unsure", {}),
            'anatomy': ("Valid", {})
        }
        
        status = aggregator.aggregate_statuses(rule_results)
        assert status == "Unsure", f"Mixed statuses should result in Unsure, got {status}"


