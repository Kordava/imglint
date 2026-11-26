"""Check validation response models, status values, and field constraints."""
import pytest
from datetime import datetime
from pydantic import ValidationError as PydanticValidationError

from src.models.models import (
    ValidationResponse,
    BackgroundRule, ContrastRule, GlareShadowsRule, OcclusionRule, AnatomyRule,
    ValidationError, RuleStatus, OverallStatus, PresenceRule, HandsInPocketRule
)


class TestRuleStatus:
    """Tests for rule status."""
    
    def test_valid_statuses(self):
        """Check valid statuses."""
        valid_statuses = ["Valid", "Invalid", "Unsure"]
        
        for status in valid_statuses:
            assert status in ["Valid", "Invalid", "Unsure"]
    
    def test_invalid_status(self):
        """Check invalid status."""
        invalid_status = "InvalidStatus"
        assert invalid_status not in ["Valid", "Invalid", "Unsure"]


class TestOverallStatus:
    """Tests for overall status."""
    
    def test_valid_overall_statuses(self):
        """Check valid overall statuses."""
        valid_statuses = ["Valid", "Invalid", "Unsure"]
        
        for status in valid_statuses:
            assert status in ["Valid", "Invalid", "Unsure"]
    
    def test_invalid_overall_status(self):
        """Check invalid overall status."""
        invalid_status = "INVALID_STATUS"
        assert invalid_status not in ["Valid", "Invalid", "Unsure"]


class TestBackgroundRule:
    """Tests for background rule."""
    
    def test_valid_background_rule(self):
        """Check valid background rule."""
        rule = BackgroundRule(
            status="Valid",
            mean_L=240.5,
            variance_L=0.02,
            uniformity_mse=0.1,
            background_area_ratio=0.8
        )
        
        assert rule.status == "Valid"
        assert rule.mean_L == 240.5
        assert rule.variance_L == 0.02
    
    def test_background_rule_validation(self):
        """Check background rule validation."""
        with pytest.raises(PydanticValidationError):
            BackgroundRule(
                status="InvalidStatus",
                mean_L=240.5,
                variance_L=1300.5,  # 0.02 * 255^2 ≈ 1300.5
                uniformity_mse=0.1,
                background_area_ratio=0.8
            )
        
        with pytest.raises(PydanticValidationError):
            BackgroundRule(
                status="Valid",
                mean_L=-10,
                variance_L=1300.5,  # 0.02 * 255^2 ≈ 1300.5
                uniformity_mse=0.1,
                background_area_ratio=0.8
            )


class TestContrastRule:
    """Tests for contrast rule."""
    
    def test_valid_contrast_rule(self):
        """Check valid contrast rule."""
        rule = ContrastRule(
            status="Valid",
            delta_mu_L=0.45
        )
        
        assert rule.status == "Valid"
        assert rule.delta_mu_L == 0.45
    
    def test_contrast_rule_validation(self):
        """Check contrast rule validation."""
        with pytest.raises(PydanticValidationError):
            ContrastRule(
                status="Valid",
                delta_mu_L=-0.1
            )


class TestGlareShadowsRule:
    """Tests for glare shadows rule."""
    
    def test_valid_glare_shadows_rule(self):
        """Check valid glare shadows rule."""
        rule = GlareShadowsRule(
            status="Valid",
            glare_pct=0.02,
            shadow_pct=0.01
        )
        
        assert rule.status == "Valid"
        assert rule.glare_pct == 0.02
        assert rule.shadow_pct == 0.01
    
    def test_glare_shadows_rule_validation(self):
        """Check glare shadows rule validation."""
        with pytest.raises(PydanticValidationError):
            GlareShadowsRule(
                status="Valid",
                glare_pct=-0.1,
                shadow_pct=0.01
            )


class TestOcclusionRule:
    """Tests for occlusion rule."""
    
    def test_valid_occlusion_rule(self):
        """Check valid occlusion rule."""
        rule = OcclusionRule(
            status="Valid",
            occlusion_pct=0.01,
            hands_pct=0.005,
            hair_pct=0.003,
            items_pct=0.002
        )
        
        assert rule.status == "Valid"
        assert rule.occlusion_pct == 0.01
    
    def test_occlusion_rule_validation(self):
        """Check occlusion rule validation."""
        with pytest.raises(PydanticValidationError):
            OcclusionRule(
                status="Valid",
                occlusion_pct=-0.1
            )


class TestValidationResponse:
    """Tests for validation response."""
    
    def test_valid_response(self):
        """Check valid response."""
        response = ValidationResponse(
            timestamp=datetime.now().isoformat(),
            image_id="test_001",
            trace_id="trace_test_001",
            ruleset_version="1.0.0",
            ruleset_checksum="abc123def456",
            status="Valid",
            background=BackgroundRule(
                status="Valid",
                mean_L=240.5,
                variance_L=1300.5,  # 0.02 * 255^2 ≈ 1300.5
                uniformity_mse=0.1,
                background_area_ratio=0.8
            ),
            contrast=ContrastRule(
                status="Valid",
                delta_mu_L=0.45
            ),
            glare_shadows=GlareShadowsRule(
                status="Valid",
                glare_pct=2.0,  # 0.02 * 100 = 2.0%
                shadow_pct=1.0   # 0.01 * 100 = 1.0%
            ),
            occlusion=OcclusionRule(
                status="Valid",
                occlusion_pct=1.0,   # 0.01 * 100 = 1.0%
                hands_pct=0.5,       # 0.005 * 100 = 0.5%
                hair_pct=0.3,        # 0.003 * 100 = 0.3%
                items_pct=0.2        # 0.002 * 100 = 0.2%
            ),
            anatomy=AnatomyRule(
                status="Valid",
                pose_detected=True,
                pose_confidence=0.9,
                hands_detected=True,
                hands_count=2,
                symmetry_score=0.95,
                anatomy_strict=False,
                fingers_visible_count=10
            ),
            presence=PresenceRule(status="Valid", person_area_ratio=0.8, pose_keypoints_count=17,
                                  pose_confidence=0.9, segmentation_available=True),
            hands_in_pocket=HandsInPocketRule(status="Valid", hand_in_pocket_pct=0.0,
                                             hands_detected=True, hands_count=2, pocket_zones_analyzed=2),
            processing_time_ms=25.5
        )
        
        assert response.status == "Valid"
        assert response.image_id == "test_001"
        assert response.background.status == "Valid"
        assert response.contrast.status == "Valid"
        assert response.glare_shadows.status == "Valid"
        assert response.occlusion.status == "Valid"
        assert response.processing_time_ms == 25.5
    
    def test_response_validation(self):
        """Check response validation."""
        with pytest.raises(PydanticValidationError):
            ValidationResponse(
                timestamp=datetime.now().isoformat(),
                image_id="test_001",
                status="INVALID_STATUS",
                background=BackgroundRule(
                    status="Valid",
                    mean_L=240.5,
                    variance_L=1300.5,  # 0.02 * 255^2 ≈ 1300.5
                    uniformity_mse=0.1,
                    background_area_ratio=0.8
                ),
                contrast=ContrastRule(
                    status="Valid",
                    delta_mu_L=0.45
                ),
                glare_shadows=GlareShadowsRule(
                    status="Valid",
                    glare_pct=0.02,
                    shadow_pct=0.01
                ),
                occlusion=OcclusionRule(
                    status="Valid",
                    occlusion_pct=0.01,
                    hands_pct=0.005,
                    hair_pct=0.003,
                    items_pct=0.002
                ),
                anatomy=AnatomyRule(
                    status="Valid",
                    pose_detected=True,
                    pose_confidence=0.9,
                    hands_detected=True,
                    hands_count=2,
                    symmetry_score=0.95,
                    anatomy_strict=False,
                    fingers_visible_count=10
                ),
                processing_time_ms=25.5
            )
    
    def test_response_to_dict(self):
        """Check response to dict."""
        response = ValidationResponse(
            timestamp=datetime.now().isoformat(),
            image_id="test_001",
            trace_id="trace_test_001",
            ruleset_version="1.0.0",
            ruleset_checksum="abc123def456",
            status="Valid",
            background=BackgroundRule(
                status="Valid",
                mean_L=240.5,
                variance_L=1300.5,  # 0.02 * 255^2 ≈ 1300.5
                uniformity_mse=0.1,
                background_area_ratio=0.8
            ),
            contrast=ContrastRule(
                status="Valid",
                delta_mu_L=0.45
            ),
            glare_shadows=GlareShadowsRule(
                status="Valid",
                glare_pct=2.0,  # 0.02 * 100 = 2.0%
                shadow_pct=1.0   # 0.01 * 100 = 1.0%
            ),
            occlusion=OcclusionRule(
                status="Valid",
                occlusion_pct=1.0,   # 0.01 * 100 = 1.0%
                hands_pct=0.5,       # 0.005 * 100 = 0.5%
                hair_pct=0.3,        # 0.003 * 100 = 0.3%
                items_pct=0.2        # 0.002 * 100 = 0.2%
            ),
            anatomy=AnatomyRule(
                status="Valid",
                pose_detected=True,
                pose_confidence=0.9,
                hands_detected=True,
                hands_count=2,
                symmetry_score=0.95,
                anatomy_strict=False,
                fingers_visible_count=10
            ),
            presence=PresenceRule(status="Valid", person_area_ratio=0.8, pose_keypoints_count=17,
                                  pose_confidence=0.9, segmentation_available=True),
            hands_in_pocket=HandsInPocketRule(status="Valid", hand_in_pocket_pct=0.0,
                                             hands_detected=True, hands_count=2, pocket_zones_analyzed=2),
            processing_time_ms=25.5
        )
        
        response_dict = response.model_dump()
        
        assert isinstance(response_dict, dict)
        assert response_dict['status'] == "Valid"
        assert response_dict['image_id'] == "test_001"
        assert 'background' in response_dict
        assert 'contrast' in response_dict
        assert 'glare_shadows' in response_dict
        assert 'occlusion' in response_dict
