"""Check image decoding, rule orchestration, and response construction."""

from contextlib import ExitStack, closing

import pytest
import numpy as np
from PIL import Image
import io
import os
import tempfile
import time
from unittest.mock import Mock, patch, MagicMock

from src.image_context import ImageContext
from src.config.config import Config
from src.validation_service import ValidationService
from src.validators.base.base_mediapipe_validator import MediaPipeBaseValidator
from src.validators.mediapipe.anatomy_validator import AnatomyValidator
from src.validators.opencv.background_validator import BackgroundValidator
from src.validators.opencv.contrast_validator import ContrastValidator
from src.validators.opencv.glare_shadows_validator import GlareShadowsValidator
from src.validators.opencv.occlusion_validator import OcclusionValidator
from src.models.models import ValidationResponse


def close_anatomy_models(rule):
    for detector in (rule._pose, rule._hands):
        if detector is not None:
            detector.close()


class TestValidationService:
    """Tests for validation service."""
    
    @pytest.fixture(autouse=True)
    def setup_service(self):
        self.config = Config()
        self.temp_files = []
        with ExitStack() as resources:
            self.resources = resources
            self.service = self.create_service(self.config)
            try:
                yield
            finally:
                for path in self.temp_files:
                    if os.path.exists(path):
                        os.remove(path)

    def create_service(self, config):
        service = ValidationService(config, artifacts=None)
        full_rules = (
            service.background_validator, service.contrast_validator, service.occlusion_validator,
            service.anatomy_validator, service.presence_validator, service.hands_in_pocket_validator,
        )
        cascade_rules = tuple(service.cascade_validator.validators.values())
        # Keep the owned detectors even when a test replaces a rule with a mock.
        for rule in (*full_rules, *cascade_rules):
            if isinstance(rule, MediaPipeBaseValidator):
                self.resources.callback(rule.close)
            elif isinstance(rule, (BackgroundValidator, OcclusionValidator)):
                self.resources.callback(rule.segmentation_helper.close)
            elif isinstance(rule, AnatomyValidator):
                self.resources.callback(close_anatomy_models, rule)
        return service

    def mock_all_validators(self):
        """Replace the individual validators with controlled doubles."""
        mock_bg = Mock()
        mock_bg.validate.return_value = ("Valid", {
            'mean_L': 235.0, 
            'variance_L': 0.035,
            'uniformity_mse': 0.02,
            'background_area_ratio': 0.65
        })
        
        mock_ct = Mock()
        mock_ct.validate.return_value = ("Valid", {'delta_mu_L': 0.42})
        
        mock_gs = Mock()
        mock_gs.validate.return_value = ("Valid", {'glare_pct': 3.0, 'shadow_pct': 2.0})
        
        mock_occ = Mock()
        mock_occ.validate.return_value = ("Valid", {
            'occlusion_pct': 1.5,
            'hands_pct': 0.5,
            'hair_pct': 0.6,
            'items_pct': 0.4
        })
        
        mock_anatomy = Mock()
        mock_anatomy.validate.return_value = ("Valid", {
            'pose_detected': True,
            'pose_confidence': 0.85,
            'hands_detected': True,
            'hands_count': 2,
            'symmetry_score': 0.78,
            'anatomy_strict': False
        })
        
        self.service.background_validator = mock_bg
        self.service.contrast_validator = mock_ct
        self.service.glare_shadows_validator = mock_gs
        self.service.occlusion_validator = mock_occ
        self.service.anatomy_validator = mock_anatomy
    
    def create_test_image(self, width=512, height=512, color=(255, 255, 255), filename=None):
        """Create test image."""
        image = Image.new('RGB', (width, height), color)
        
        if filename is None:
            temp_fd, temp_path = tempfile.mkstemp(suffix='.jpg', prefix='test_image_')
            os.close(temp_fd)
            self.temp_files.append(temp_path)
        else:
            temp_path = filename
        
        image.save(temp_path, format='JPEG')
        return temp_path
    
    def create_test_image_bytes(self, width=512, height=512, color=(255, 255, 255)):
        """Create test image bytes."""
        image = Image.new('RGB', (width, height), color)
        img_bytes = io.BytesIO()
        image.save(img_bytes, format='JPEG')
        return img_bytes.getvalue()
    
    def test_background_validator_valid(self):
        """Check background validator valid."""
        image_bytes = self.create_test_image_bytes(color=(240, 240, 240))
        image = self.service._bytes_to_image(image_bytes)
        
        with patch('src.validators.opencv.background_validator.SegmentationHelper'):
            validator = BackgroundValidator({
                'background_min_mean_L': 200.0,
                'background_max_var_L': 0.047
            })
            
            mock_bg_mask = np.ones((image.shape[0], image.shape[1]), dtype=np.uint8) * 255
            validator.segmentation_helper.get_background_mask = Mock(return_value=mock_bg_mask)
            
            status, metrics = validator.validate(image)
            
            assert status in ["Valid", "Invalid", "Unsure"]
            assert 'mean_L' in metrics
            assert 'variance_L' in metrics
    
    def test_background_validator_invalid(self):
        """Check background validator invalid."""
        image_bytes = self.create_test_image_bytes(color=(50, 50, 50))
        image = self.service._bytes_to_image(image_bytes)
        
        with patch('src.validators.opencv.background_validator.SegmentationHelper'):
            validator = BackgroundValidator({
                'background_min_mean_L': 200.0,
                'background_max_var_L': 0.047
            })
            
            mock_bg_mask = np.ones((image.shape[0], image.shape[1]), dtype=np.uint8) * 255
            validator.segmentation_helper.get_background_mask = Mock(return_value=mock_bg_mask)
            
            status, metrics = validator.validate(image)
            
            assert status == "Invalid"
            assert 'mean_L' in metrics
    
    def test_contrast_validator_valid(self):
        """Check contrast validator valid."""
        image = np.ones((512, 512, 3), dtype=np.uint8) * 255
        image[100:400, 100:400] = [50, 50, 50]
        
        validator = ContrastValidator({})
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[100:400, 100:400] = 255
        with closing(validator), patch.object(validator, "_get_clothing_roi", return_value=mask):
            status, metrics = validator.validate(ImageContext(image))

        assert status == "Valid"
        assert 12 <= metrics["contrast_border_deltaE_p50"] <= metrics["contrast_border_deltaE_p90"]

    def test_glare_shadows_validator(self):
        """Check glare shadows validator."""
        validator = GlareShadowsValidator({
            'glare_shadows_max_glare_pct': 0.05,
            'glare_shadows_max_shadow_pct': 0.05
        })
        
        image = np.ones((256, 256, 3), dtype=np.uint8) * 128
        
        status, metrics = validator.validate(image)
        
        assert status in ["Valid", "Invalid", "Unsure"]
        assert 'glare_pct' in metrics
        assert 'shadow_pct' in metrics
        assert metrics['glare_pct'] >= 0.0
        assert metrics['shadow_pct'] >= 0.0
    
    def test_occlusion_validator(self):
        """Check occlusion validator."""
        with patch('src.validators.opencv.occlusion_validator.SegmentationHelper'):
            validator = OcclusionValidator({
                'occlusion_valid_max': 0.02,
                'occlusion_unsure_max': 0.05,
                'min_component_area_ratio': 0.02,
                'edge_ignore_ratio': 0.01
            })
            
            image = np.ones((256, 256, 3), dtype=np.uint8) * 128
            mock_clothes_mask = np.ones((256, 256), dtype=np.uint8) * 255
            mock_empty_mask = np.zeros((256, 256), dtype=np.uint8)
            
            validator.segmentation_helper.get_clothes_mask = Mock(return_value=mock_clothes_mask)
            validator.segmentation_helper.get_hands_mask = Mock(return_value=mock_empty_mask)
            validator.segmentation_helper.get_hair_mask = Mock(return_value=mock_empty_mask)
            validator.segmentation_helper.get_items_mask = Mock(return_value=mock_empty_mask)
            validator.segmentation_helper.get_component_analysis = Mock(return_value={
                'total_components': 0, 'valid_components': 0
            })
            
            masks = {
                "clothes": mock_clothes_mask, "hands": mock_empty_mask,
                "hair": mock_empty_mask, "items": mock_empty_mask,
            }
            with patch("src.validators.opencv.segmentation_helper.SegmentationHelper") as factory:
                helper = factory.return_value
                for name, mask in masks.items():
                    getattr(helper, f"get_{name}_mask").return_value = mask
                status, metrics = validator.validate(image)

            assert status == "Valid"
            assert metrics["occlusion_pct"] == 0.0

    def test_full_validation_service(self):
        """Check full validation service."""
        self.mock_all_validators()
        image_bytes = self.create_test_image_bytes(color=(240, 240, 240))
        
        result = self.service.validate_image(image_bytes, "test_image")
        
        assert hasattr(result, 'timestamp')
        assert hasattr(result, 'image_id')
        assert hasattr(result, 'status')
        assert hasattr(result, 'background')
        assert hasattr(result, 'contrast')
        assert hasattr(result, 'glare_shadows')
        assert hasattr(result, 'occlusion')
        assert hasattr(result, 'anatomy')
        assert hasattr(result, 'processing_time_ms')
        
        assert result.status in ["Valid", "Invalid", "Unsure"]
        assert result.background.status in ["Valid", "Invalid", "Unsure"]
        assert result.contrast.status in ["Valid", "Invalid", "Unsure"]
        assert result.glare_shadows.status in ["Valid", "Invalid", "Unsure"]
        assert result.occlusion.status in ["Valid", "Invalid", "Unsure"]
        assert result.anatomy.status in ["Valid", "Invalid", "Unsure"]
        
        assert result.background.mean_L >= 0.0
        assert result.background.variance_L >= 0.0
        assert result.contrast.delta_mu_L >= 0.0
        assert result.glare_shadows.glare_pct >= 0.0
        assert result.glare_shadows.shadow_pct >= 0.0
        assert result.occlusion.occlusion_pct >= 0.0
        assert result.processing_time_ms >= 0.0
    
    def test_validate_image_with_objects(self):
        """Check validation: image with objects."""
        image = Image.new('RGB', (512, 512), (240, 240, 240))
        for i in range(200, 312):
            for j in range(200, 312):
                image.putpixel((i, j), (50, 50, 50))
        
        img_bytes = io.BytesIO()
        image.save(img_bytes, format='JPEG')
        image_bytes = img_bytes.getvalue()
        
        response = self.service.validate_image(image_bytes, "test_002")
        
        assert isinstance(response, ValidationResponse)
        assert response.image_id == "test_002"
        assert response.status in ["Valid", "Invalid", "Unsure"]
    
    def test_validate_image_different_sizes(self):
        """Check validation: image different sizes."""
        sizes = [(100, 100), (512, 512), (1024, 1024), (2000, 2000)]
        
        for width, height in sizes:
            image_bytes = self.create_test_image_bytes(width=width, height=height)
            
            response = self.service.validate_image(image_bytes, f"test_{width}x{height}")
            
            assert isinstance(response, ValidationResponse)
            assert response.image_id == f"test_{width}x{height}"
            assert response.processing_time_ms > 0
    
    def test_validate_image_without_id(self):
        """Check validation: image without ID."""
        image_bytes = self.create_test_image_bytes()
        
        response = self.service.validate_image(image_bytes)
        
        assert isinstance(response, ValidationResponse)
        assert response.image_id is not None
    
    def test_validate_image_error_handling(self):
        """Check validation: image error handling."""
        invalid_bytes = b"invalid image data"
        
        with pytest.raises(Exception):
            self.service.validate_image(invalid_bytes, "test_error")
    
    def test_validate_image_empty_bytes(self):
        """Check validation: image empty bytes."""
        empty_bytes = b""
        
        with pytest.raises(Exception):
            self.service.validate_image(empty_bytes, "test_empty")
    
    def test_validate_image_none_bytes(self):
        """Check validation: image none bytes."""
        with pytest.raises(Exception):
            self.service.validate_image(None, "test_none")
    
    def test_validate_image_performance(self):
        """Check validation: image performance."""
        self.mock_all_validators()
        large_image_bytes = self.create_test_image_bytes(width=2000, height=2000)
        
        start_time = time.time()
        response = self.service.validate_image(large_image_bytes, "test_performance")
        end_time = time.time()
        
        assert (end_time - start_time) < 2.0
        assert isinstance(response, ValidationResponse)
    
    def test_validate_image_with_custom_config(self):
        """Check validation: image with custom config."""
        custom_config = Config(
            downscale_to=512,
            max_processing_time_ms=200
        )
        custom_service = self.create_service(custom_config)
        
        mock_bg = Mock()
        mock_bg.validate.return_value = ("Valid", {
            'mean_L': 235.0, 'variance_L': 0.035,
            'uniformity_mse': 0.02, 'background_area_ratio': 0.65
        })
        mock_ct = Mock()
        mock_ct.validate.return_value = ("Valid", {'delta_mu_L': 0.42})
        mock_gs = Mock()
        mock_gs.validate.return_value = ("Valid", {'glare_pct': 3.0, 'shadow_pct': 2.0})
        mock_occ = Mock()
        mock_occ.validate.return_value = ("Valid", {
            'occlusion_pct': 1.5, 'hands_pct': 0.5, 'hair_pct': 0.6, 'items_pct': 0.4
        })
        mock_anatomy = Mock()
        mock_anatomy.validate.return_value = ("Valid", {
            'pose_detected': True, 'pose_confidence': 0.85,
            'hands_detected': True, 'hands_count': 2,
            'symmetry_score': 0.78, 'anatomy_strict': False
        })
        
        custom_service.background_validator = mock_bg
        custom_service.contrast_validator = mock_ct
        custom_service.glare_shadows_validator = mock_gs
        custom_service.occlusion_validator = mock_occ
        custom_service.anatomy_validator = mock_anatomy
        
        image_bytes = self.create_test_image_bytes()
        
        response = custom_service.validate_image(image_bytes, "test_custom")
        
        assert isinstance(response, ValidationResponse)
        assert response.processing_time_ms > 0
    
    def test_validate_image_with_mock_validators(self):
        """Check validation: image with mock validators."""
        mock_bg = Mock()
        mock_bg.validate.return_value = ("Valid", {'mean_L': 240.0, 'variance_L': 0.02, 'uniformity_mse': 0.01, 'background_area_ratio': 0.7})
        
        mock_ct = Mock()
        mock_ct.validate.return_value = ("Valid", {'delta_mu_L': 0.45})
        
        mock_gs = Mock()
        mock_gs.validate.return_value = ("Valid", {'glare_pct': 0.02, 'shadow_pct': 0.01})
        
        mock_occ = Mock()
        mock_occ.validate.return_value = ("Valid", {'occlusion_pct': 0.01, 'hands_pct': 0.0, 'hair_pct': 0.0, 'items_pct': 0.01})
        
        mock_anatomy = Mock()
        mock_anatomy.validate.return_value = ("Valid", {'pose_detected': True, 'pose_confidence': 0.8, 'hands_detected': False, 'hands_count': 0, 'symmetry_score': 0.75, 'anatomy_strict': False})
        
        self.service.background_validator = mock_bg
        self.service.contrast_validator = mock_ct
        self.service.glare_shadows_validator = mock_gs
        self.service.occlusion_validator = mock_occ
        self.service.anatomy_validator = mock_anatomy
        
        image_bytes = self.create_test_image_bytes()
        
        response = self.service.validate_image(image_bytes, "test_mock")
        
        assert isinstance(response, ValidationResponse)
        assert response.status == "Valid"
        
        mock_bg.validate.assert_called_once()
        mock_ct.validate.assert_called_once()
        mock_gs.validate.assert_called_once()
        mock_occ.validate.assert_called_once()
        mock_anatomy.validate.assert_called_once()
    
    def test_validate_image_with_validator_errors(self):
        """Check validation: image with validator errors."""
        mock_bg = Mock()
        mock_bg.validate.side_effect = Exception("Background validation error")
        
        mock_ct = Mock()
        mock_ct.validate.return_value = ("Valid", {'delta_mu_L': 0.45})
        
        mock_gs = Mock()
        mock_gs.validate.return_value = ("Valid", {'glare_pct': 0.02, 'shadow_pct': 0.01})
        
        mock_occ = Mock()
        mock_occ.validate.return_value = ("Valid", {'occlusion_pct': 0.01, 'hands_pct': 0.0, 'hair_pct': 0.0, 'items_pct': 0.01})
        
        mock_anatomy = Mock()
        mock_anatomy.validate.return_value = ("Valid", {'pose_detected': True, 'pose_confidence': 0.8, 'hands_detected': False, 'hands_count': 0, 'symmetry_score': 0.75, 'anatomy_strict': False})
        
        self.service.background_validator = mock_bg
        self.service.contrast_validator = mock_ct
        self.service.glare_shadows_validator = mock_gs
        self.service.occlusion_validator = mock_occ
        self.service.anatomy_validator = mock_anatomy
        
        image_bytes = self.create_test_image_bytes()
        
        response = self.service.validate_image(image_bytes, "test_error")
        
        assert isinstance(response, ValidationResponse)
        assert response.status == "Invalid"
        assert response.background.status == "Invalid"
    
    def test_validate_image_with_partial_errors(self):
        """Check validation: image with partial errors."""
        mock_bg = Mock()
        mock_bg.validate.return_value = ("Valid", {'mean_L': 240.0, 'variance_L': 0.02, 'uniformity_mse': 0.01, 'background_area_ratio': 0.7})
        
        mock_ct = Mock()
        mock_ct.validate.side_effect = Exception("Contrast validation error")
        
        mock_gs = Mock()
        mock_gs.validate.return_value = ("Valid", {'glare_pct': 0.02, 'shadow_pct': 0.01})
        
        mock_occ = Mock()
        mock_occ.validate.return_value = ("Valid", {'occlusion_pct': 0.01, 'hands_pct': 0.0, 'hair_pct': 0.0, 'items_pct': 0.01})
        
        mock_anatomy = Mock()
        mock_anatomy.validate.return_value = ("Valid", {'pose_detected': True, 'pose_confidence': 0.8, 'hands_detected': False, 'hands_count': 0, 'symmetry_score': 0.75, 'anatomy_strict': False})
        
        self.service.background_validator = mock_bg
        self.service.contrast_validator = mock_ct
        self.service.glare_shadows_validator = mock_gs
        self.service.occlusion_validator = mock_occ
        self.service.anatomy_validator = mock_anatomy
        
        image_bytes = self.create_test_image_bytes()
        
        response = self.service.validate_image(image_bytes, "test_partial_error")
        
        assert isinstance(response, ValidationResponse)
        assert response.status in ["Unsure", "Invalid"]
        assert response.background.status == "Valid"
        assert response.contrast.status == "Invalid"
    
    def test_validate_image_with_unsure_statuses(self):
        """Check validation: image with unsure statuses."""
        mock_bg = Mock()
        mock_bg.validate.return_value = ("Valid", {'mean_L': 240.0, 'variance_L': 0.02, 'uniformity_mse': 0.01, 'background_area_ratio': 0.7})
        
        mock_ct = Mock()
        mock_ct.validate.return_value = ("Unsure", {'delta_mu_L': 0.25})
        
        mock_gs = Mock()
        mock_gs.validate.return_value = ("Valid", {'glare_pct': 0.02, 'shadow_pct': 0.01})
        
        mock_occ = Mock()
        mock_occ.validate.return_value = ("Valid", {'occlusion_pct': 0.01, 'hands_pct': 0.0, 'hair_pct': 0.0, 'items_pct': 0.01})
        
        mock_anatomy = Mock()
        mock_anatomy.validate.return_value = ("Valid", {'pose_detected': True, 'pose_confidence': 0.8, 'hands_detected': False, 'hands_count': 0, 'symmetry_score': 0.75, 'anatomy_strict': False})
        
        self.service.background_validator = mock_bg
        self.service.contrast_validator = mock_ct
        self.service.glare_shadows_validator = mock_gs
        self.service.occlusion_validator = mock_occ
        self.service.anatomy_validator = mock_anatomy
        
        image_bytes = self.create_test_image_bytes()
        
        response = self.service.validate_image(image_bytes, "test_unsure")
        
        assert isinstance(response, ValidationResponse)
        assert response.status == "Unsure"
        assert response.contrast.status == "Unsure"
    
    def test_validate_image_metrics_calculation(self):
        """Check validation: image metrics calculation."""
        mock_bg = Mock()
        mock_bg.validate.return_value = ("Valid", {
            'mean_L': 235.5, 
            'variance_L': 0.035,
            'uniformity_mse': 0.02,
            'background_area_ratio': 0.65
        })
        
        mock_ct = Mock()
        mock_ct.validate.return_value = ("Valid", {'delta_mu_L': 0.42})
        
        mock_gs = Mock()
        mock_gs.validate.return_value = ("Valid", {'glare_pct': 3.5, 'shadow_pct': 2.1})
        
        mock_occ = Mock()
        mock_occ.validate.return_value = ("Valid", {
            'occlusion_pct': 1.8,
            'hands_pct': 0.5,
            'hair_pct': 0.8,
            'items_pct': 0.5
        })
        
        mock_anatomy = Mock()
        mock_anatomy.validate.return_value = ("Valid", {
            'pose_detected': True,
            'pose_confidence': 0.85,
            'hands_detected': True,
            'hands_count': 2,
            'symmetry_score': 0.78,
            'anatomy_strict': False
        })
        
        self.service.background_validator = mock_bg
        self.service.contrast_validator = mock_ct
        self.service.glare_shadows_validator = mock_gs
        self.service.occlusion_validator = mock_occ
        self.service.anatomy_validator = mock_anatomy
        
        image_bytes = self.create_test_image_bytes()
        response = self.service.validate_image(image_bytes, "test_metrics")
        
        assert isinstance(response.background.mean_L, float)
        assert isinstance(response.background.variance_L, float)
        assert isinstance(response.contrast.delta_mu_L, float)
        assert isinstance(response.glare_shadows.glare_pct, float)
        assert isinstance(response.glare_shadows.shadow_pct, float)
        assert isinstance(response.occlusion.occlusion_pct, float)
        
        assert 0 <= response.background.mean_L <= 255
        assert 0 <= response.background.variance_L <= 65025  # 0..255²
        assert 0 <= response.contrast.delta_mu_L <= 1
        assert 0 <= response.glare_shadows.glare_pct <= 100
        assert 0 <= response.glare_shadows.shadow_pct <= 100
        assert 0 <= response.occlusion.occlusion_pct <= 100
    
    def test_validate_image_timestamp(self):
        """Check validation: image timestamp."""
        self.mock_all_validators()
        image_bytes = self.create_test_image_bytes()
        
        response = self.service.validate_image(image_bytes, "test_timestamp")
        
        assert response.timestamp is not None
        from datetime import datetime, timedelta
        timestamp = datetime.fromisoformat(response.timestamp)
        now = datetime.utcnow()
        assert now - timedelta(seconds=10) <= timestamp <= now
    
    def test_validate_image_processing_time(self):
        """Check validation: image processing time."""
        self.mock_all_validators()
        image_bytes = self.create_test_image_bytes()
        
        response = self.service.validate_image(image_bytes, "test_processing_time")
        
        assert response.processing_time_ms > 0
        assert isinstance(response.processing_time_ms, float)
        assert response.processing_time_ms < 1000
    
    def test_validate_image_response_serialization(self):
        """Check validation: image response serialization."""
        self.mock_all_validators()
        image_bytes = self.create_test_image_bytes()
        
        response = self.service.validate_image(image_bytes, "test_serialization")
        
        response_dict = response.model_dump()
        assert isinstance(response_dict, dict)
        assert 'timestamp' in response_dict
        assert 'image_id' in response_dict
        assert 'status' in response_dict
        assert 'background' in response_dict
        assert 'contrast' in response_dict
        assert 'glare_shadows' in response_dict
        assert 'occlusion' in response_dict
        assert 'anatomy' in response_dict
        assert 'processing_time_ms' in response_dict


if __name__ == "__main__":
    pytest.main([__file__])
