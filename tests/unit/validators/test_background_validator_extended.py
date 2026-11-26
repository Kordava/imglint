"""Check background mask edge cases and optional evidence output."""
import pytest
import numpy as np
from unittest.mock import patch, Mock

from src.validators.opencv.background_validator import BackgroundValidator
from tests.utils import TestImageFactory


class TestBackgroundValidatorExtended:
    """Tests for background validator extended."""
    
    @pytest.fixture
    def validator_config(self):
        """Provide the validator config used by the tests."""
        return {
            'background_min_mean_L': 200.0,
            'background_max_var_L': 0.047,
            'artifacts_enabled': True
        }
    
    @pytest.fixture
    def mock_artifacts(self):
        """Provide the mock artifacts used by the tests."""
        mock = Mock()
        mock.save_background_mask.return_value = "file:///path/to/mask.png"
        return mock
    
    @pytest.fixture
    def validator(self, validator_config, mock_artifacts):
        """Provide the validator used by the tests."""
        return BackgroundValidator(validator_config, artifacts=mock_artifacts)
    
    @pytest.fixture
    def test_image(self):
        """Check image."""
        return TestImageFactory.create_image_array(512, 512, (240, 240, 240))
    
    @patch('src.validators.opencv.background_validator.SegmentationHelper')
    def test_validate_with_segmentation(self, mock_seg_helper, validator, test_image):
        """Check validation: with segmentation."""
        mock_background_mask = np.ones((512, 512), dtype=np.uint8) * 255
        mock_seg_helper.return_value.get_background_mask.return_value = mock_background_mask
        
        validator.segmentation_helper = mock_seg_helper.return_value
        
        status, metrics = validator.validate(test_image)
        
        assert status in ["Valid", "Invalid", "Unsure"]
        assert 'mean_L' in metrics
        assert 'variance_L' in metrics
        assert 'uniformity_mse' in metrics
        assert 'background_area_ratio' in metrics
    
    @patch('src.validators.opencv.background_validator.SegmentationHelper')
    def test_validate_saves_evidence(self, mock_seg_helper, validator, test_image):
        """Check validation: saves evidence."""
        mock_background_mask = np.ones((512, 512), dtype=np.uint8) * 255
        mock_seg_helper.return_value.get_background_mask.return_value = mock_background_mask
        validator.segmentation_helper = mock_seg_helper.return_value
        
        status, metrics = validator.validate(test_image)
        
        validator.artifacts.save_background_mask.assert_called_once()
        
        assert 'evidence_url' in metrics
        assert metrics['evidence_url'] == "file:///path/to/mask.png"
    
    def test_calculate_uniformity(self, validator):
        """Check calculation of uniformity."""
        uniform_pixels = np.full(1000, 200, dtype=np.uint8)
        uniformity = validator._calculate_uniformity(uniform_pixels)
        
        assert uniformity == 0.0
        
        non_uniform_pixels = np.array([100, 150, 200, 250] * 250, dtype=np.uint8)
        uniformity2 = validator._calculate_uniformity(non_uniform_pixels)
        
        assert uniformity2 > 0.0
    
    def test_calculate_uniformity_empty(self, validator):
        """Check uniformity calculation for an empty region."""
        empty_pixels = np.array([], dtype=np.uint8)
        uniformity = validator._calculate_uniformity(empty_pixels)
        
        assert uniformity == 1.0
    
    def test_determine_status_with_uniformity(self, validator):
        """Check determine status with uniformity."""
        status = validator._determine_status(mean_L=220.0, variance_L=0.03, uniformity_mse=0.02)
        assert status == "Valid"
        
        status = validator._determine_status(mean_L=220.0, variance_L=0.03, uniformity_mse=0.08)
        assert status == "Unsure"
        
        status = validator._determine_status(mean_L=150.0, variance_L=0.03, uniformity_mse=0.02)
        assert status == "Invalid"
        
        status = validator._determine_status(mean_L=220.0, variance_L=0.08, uniformity_mse=0.02)
        assert status == "Invalid"
    
    @patch('src.validators.opencv.segmentation_helper.SegmentationHelper')
    def test_validate_no_background_detected(self, mock_seg_helper, validator, test_image):
        """Check validation: no background detected."""
        mock_background_mask = np.zeros((512, 512), dtype=np.uint8)
        mock_seg_helper.return_value.get_background_mask.return_value = mock_background_mask
        
        status, metrics = validator.validate(test_image)
        
        assert status == "Invalid"
        assert 'error' in metrics
        assert 'No background detected' in metrics['error']
    
    @patch('src.validators.opencv.segmentation_helper.SegmentationHelper')
    def test_validate_partial_background(self, mock_seg_helper, validator, test_image):
        """Check validation: partial background."""
        mock_background_mask = np.zeros((512, 512), dtype=np.uint8)
        mock_background_mask[:, :256] = 255
        mock_seg_helper.return_value.get_background_mask.return_value = mock_background_mask
        
        status, metrics = validator.validate(test_image)
        
        assert status in ["Valid", "Invalid", "Unsure"]
        assert 'background_area_ratio' in metrics
        assert 0.4 < metrics['background_area_ratio'] < 0.6
    
    def test_metrics_types(self, validator, test_image):
        """Check metrics types."""
        with patch.object(validator, 'segmentation_helper') as mock_helper:
            mock_helper.get_background_mask.return_value = np.ones((512, 512), dtype=np.uint8) * 255
            
            status, metrics = validator.validate(test_image)
            
            assert isinstance(metrics['mean_L'], float)
            assert isinstance(metrics['variance_L'], float)
            assert isinstance(metrics['uniformity_mse'], float)
            assert isinstance(metrics['background_area_ratio'], float)
            assert isinstance(metrics.get('evidence_url'), (str, type(None)))
    
    def test_metrics_ranges(self, validator, test_image):
        """Check metrics ranges."""
        with patch.object(validator, 'segmentation_helper') as mock_helper:
            mock_helper.get_background_mask.return_value = np.ones((512, 512), dtype=np.uint8) * 255
            
            status, metrics = validator.validate(test_image)
            
            assert 0 <= metrics['mean_L'] <= 255
            assert 0 <= metrics['variance_L'] <= 1.0
            assert 0 <= metrics['uniformity_mse'] <= 1.0
            assert 0 <= metrics['background_area_ratio'] <= 1.0
    
    @patch('src.validators.opencv.background_validator.SegmentationHelper')
    def test_validate_artifact_save_error(self, mock_seg_helper, validator, test_image):
        """Check validation when saving an artifact fails."""
        mock_background_mask = np.ones((512, 512), dtype=np.uint8) * 255
        mock_seg_helper.return_value.get_background_mask.return_value = mock_background_mask
        validator.segmentation_helper = mock_seg_helper.return_value
        
        validator.artifacts.save_background_mask.return_value = None
        
        status, metrics = validator.validate(test_image)
        
        assert status in ["Valid", "Invalid", "Unsure"]
        assert metrics.get('evidence_url') is None


class TestBackgroundValidatorPerformance:
    """Tests for background validator performance."""
    
    @pytest.fixture
    def validator(self):
        """Provide the validator used by the tests."""
        return BackgroundValidator({
            'background_min_mean_L': 200.0,
            'background_max_var_L': 0.047
        })
    
    def test_validate_performance_small_image(self, validator):
        """Check validation: performance small image."""
        import time
        
        image = TestImageFactory.create_image_array(256, 256)
        
        with patch.object(validator, 'segmentation_helper') as mock_helper:
            mock_helper.get_background_mask.return_value = np.ones((256, 256), dtype=np.uint8) * 255
            
            start = time.time()
            status, metrics = validator.validate(image)
            duration = time.time() - start
            
            assert duration < 1.0
    
    def test_validate_performance_large_image(self, validator):
        """Check validation: performance large image."""
        import time
        
        image = TestImageFactory.create_image_array(2048, 2048)
        
        with patch.object(validator, 'segmentation_helper') as mock_helper:
            mock_helper.get_background_mask.return_value = np.ones((2048, 2048), dtype=np.uint8) * 255
            
            start = time.time()
            status, metrics = validator.validate(image)
            duration = time.time() - start
            
            assert duration < 5.0


if __name__ == "__main__":
    pytest.main([__file__, '-v'])



