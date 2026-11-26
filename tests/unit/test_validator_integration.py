"""Check how multiple validators share preprocessed data in an image context."""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from src.image_context import ImageContext
from src.validators.opencv.background_validator import BackgroundValidator
from src.validators.opencv.contrast_validator import ContrastValidator
from src.validators.opencv.glare_shadows_validator import GlareShadowsValidator
from src.validators.opencv.occlusion_validator import OcclusionValidator
from src.validators.mediapipe.anatomy_validator import AnatomyValidator


class TestValidatorImageContextIntegration:
    """Tests for validator image context integration."""

    @pytest.fixture
    def sample_image(self):
        """Provide the sample image used by the tests."""
        return np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

    @pytest.fixture
    def image_context(self, sample_image):
        """Provide the image context used by the tests."""
        return ImageContext(sample_image, downscale_to=512)

    @pytest.fixture
    def background_validator(self):
        """Provide the background validator used by the tests."""
        config = {
            'background_enabled': True,
            'background_min_mean_L': 200.0,
            'background_max_var_L': 0.047
        }
        return BackgroundValidator(config)

    @pytest.fixture
    def contrast_validator(self):
        """Provide the contrast validator used by the tests."""
        config = {
            'contrast_enabled': True,
            'contrast_delta_mu_L': 0.3
        }
        return ContrastValidator(config)

    @pytest.fixture
    def glare_shadows_validator(self):
        """Provide the glare shadows validator used by the tests."""
        config = {
            'glare_shadows_enabled': True,
            'glare_shadows_max_glare_pct': 0.05,
            'glare_shadows_max_shadow_pct': 0.05
        }
        return GlareShadowsValidator(config)

    @pytest.fixture
    def occlusion_validator(self):
        """Provide the occlusion validator used by the tests."""
        config = {
            'occlusion_enabled': True,
            'occlusion_valid_max': 0.02,
            'occlusion_unsure_max': 0.05
        }
        return OcclusionValidator(config)

    @pytest.fixture
    def anatomy_validator(self):
        """Provide the anatomy validator used by the tests."""
        config = {
            'anatomy_enabled': True,
            'anatomy_strict': False
        }
        return AnatomyValidator(config)

    def test_background_validator_with_image_context(self, background_validator, image_context):
        """Check background validator with image context."""
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_background_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            
            status, metrics = background_validator.validate(image_context)
            
            assert status in ["Valid", "Invalid", "Unsure"]
            assert isinstance(metrics, dict)
            assert 'mean_L' in metrics
            assert 'variance_L' in metrics
            assert 'uniformity_mse' in metrics
            assert 'background_area_ratio' in metrics

    @pytest.mark.parametrize('measurement_fails', [False, True])
    def test_background_validator_closes_only_owned_context(
        self, background_validator, sample_image, image_context, measurement_fails
    ):
        owned_helper = Mock()
        borrowed_helper = Mock()
        mask = np.full(sample_image.shape[:2], 255, dtype=np.uint8)
        owned_helper.get_background_mask.return_value = mask
        borrowed_helper.get_background_mask.return_value = mask

        with patch(
            'src.validators.opencv.segmentation_helper.SegmentationHelper',
            side_effect=[owned_helper, borrowed_helper],
        ), patch.object(
            background_validator, '_determine_status', wraps=background_validator._determine_status
        ) as determine_status:
            if measurement_fails:
                determine_status.side_effect = RuntimeError('measurement failed')

            try:
                direct_result = background_validator.validate(sample_image)
                if measurement_fails:
                    assert direct_result == ('Invalid', {'error': 'measurement failed'})
                else:
                    assert direct_result[1]['background_area_ratio'] == 1.0
                    assert 'mean_L' in direct_result[1]
                owned_helper.close.assert_called_once_with()

                assert background_validator.validate(image_context) == direct_result
                borrowed_helper.get_background_mask.assert_called_once()
                borrowed_helper.close.assert_not_called()
            finally:
                image_context.close()

        borrowed_helper.close.assert_called_once_with()

    def test_contrast_validator_with_image_context(self, contrast_validator, image_context):
        """Check contrast validator with image context."""
        status, metrics = contrast_validator.validate(image_context)
        
        assert status in ["Valid", "Invalid", "Unsure"]
        assert isinstance(metrics, dict)
        assert 0 <= metrics["contrast_border_deltaE_p50"] <= metrics["contrast_border_deltaE_p90"]

    def test_glare_shadows_validator_with_image_context(self, glare_shadows_validator, image_context):
        """Check glare shadows validator with image context."""
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_clothes_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            
            status, metrics = glare_shadows_validator.validate(image_context)
            
            assert status in ["Valid", "Invalid", "Unsure"]
            assert isinstance(metrics, dict)
            assert 'glare_pct' in metrics
            assert 'shadow_pct' in metrics

    def test_occlusion_validator_with_image_context(self, occlusion_validator, image_context):
        """Check occlusion validator with image context."""
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_clothes_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            mock_helper.get_hands_mask.return_value = np.zeros((100, 100), dtype=np.uint8)
            mock_helper.get_hair_mask.return_value = np.zeros((100, 100), dtype=np.uint8)
            mock_helper.get_items_mask.return_value = np.zeros((100, 100), dtype=np.uint8)
            
            status, metrics = occlusion_validator.validate(image_context)
            
            assert status in ["Valid", "Invalid", "Unsure"]
            assert isinstance(metrics, dict)
            assert 'occlusion_pct' in metrics
            assert 'hands_pct' in metrics
            assert 'hair_pct' in metrics
            assert 'items_pct' in metrics

    def test_anatomy_validator_with_image_context(self, anatomy_validator, image_context):
        """Check anatomy validator with image context."""
        status, metrics = anatomy_validator.validate(image_context)
        
        assert status in ["Valid", "Invalid", "Unsure"]
        assert isinstance(metrics, dict)
        assert 'pose_detected' in metrics
        assert 'pose_confidence' in metrics
        assert 'hands_detected' in metrics
        assert 'hands_count' in metrics
        assert 'symmetry_score' in metrics

    def test_validator_backward_compatibility(self, background_validator, sample_image):
        """Check validator backward compatibility."""
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_background_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            
            status, metrics = background_validator.validate(sample_image)
            
            assert status in ["Valid", "Invalid", "Unsure"]
            assert isinstance(metrics, dict)

    def test_image_context_caching_across_validators(self, sample_image):
        """Check image context caching across validators."""
        ctx = ImageContext(sample_image, downscale_to=256)
        
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_background_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            mock_helper.get_person_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            
            bg_validator = BackgroundValidator({'background_enabled': True, 'background_min_mean_L': 200.0, 'background_max_var_L': 0.047})
            gs_validator = GlareShadowsValidator({'glare_shadows_enabled': True, 'glare_shadows_max_glare_pct': 0.05, 'glare_shadows_max_shadow_pct': 0.05})
            
            bg_validator.validate(ctx)
            gs_validator.validate(ctx)
            bg_validator.validate(ctx)
            gs_validator.validate(ctx)
            
            assert mock_helper.get_background_mask.call_count == 1
            assert mock_helper.get_person_mask.call_count == 1
            
            assert 'background' in ctx._masks
            assert 'person' in ctx._masks
            ctx.close()

    def test_image_context_lazy_loading(self, sample_image):
        """Check image context lazy loading."""
        ctx = ImageContext(sample_image, downscale_to=256)
        
        assert ctx._gray is None
        assert ctx._lab is None
        assert ctx._hsv is None
        assert ctx._downscaled is None
        
        gray = ctx.get_gray()
        lab = ctx.get_lab()
        hsv = ctx.get_hsv()
        downscaled = ctx.get_downscaled()
        
        assert ctx._gray is not None
        assert ctx._lab is not None
        assert ctx._hsv is not None
        assert ctx._downscaled is not None
        
        assert gray is ctx.get_gray()
        assert lab is ctx.get_lab()
        assert hsv is ctx.get_hsv()
        assert downscaled is ctx.get_downscaled()

    def test_image_context_mask_caching(self, sample_image):
        """Check image context mask caching."""
        ctx = ImageContext(sample_image, downscale_to=256)
        
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_person_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            mock_helper.get_clothes_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 128
            
            person_mask1 = ctx.get_mask('person')
            person_mask2 = ctx.get_mask('person')
            clothes_mask = ctx.get_mask('clothes')
            
            assert person_mask1 is person_mask2
            assert person_mask1 is not clothes_mask
            
            assert mock_helper.get_person_mask.call_count == 1
            assert mock_helper.get_clothes_mask.call_count == 1

    def test_image_context_roi_analysis(self, sample_image):
        """Check image context ROI analysis."""
        ctx = ImageContext(sample_image, downscale_to=256)
        
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_clothes_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            
            image, mask = ctx.get_roi_analysis_image('clothes', 'glare_shadows')
            
            assert image.shape == ctx.get_downscaled().shape
            assert mask.shape == image.shape[:2]
            
            image2, mask2 = ctx.get_roi_analysis_image('clothes', 'glare_shadows')
            assert image is image2
            assert mask is mask2

    def test_image_context_scale_metric(self, sample_image):
        """Check image context scale metric."""
        ctx = ImageContext(sample_image, downscale_to=256)
        
        ctx._scale_factor = 0.5
        
        area_metric = ctx.scale_metric(100.0, 'area')
        length_metric = ctx.scale_metric(100.0, 'length')
        density_metric = ctx.scale_metric(100.0, 'density')
        
        assert area_metric == 400.0  # 100 / (0.5^2)
        assert length_metric == 200.0  # 100 / 0.5
        assert density_metric == 100.0

    def test_image_context_error_handling(self, sample_image):
        """Check image context error handling."""
        ctx = ImageContext(sample_image, downscale_to=256)
        
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_person_mask.side_effect = Exception("Test error")
            
            mask = ctx.get_mask('person')
            expected = np.zeros((100, 100), dtype=np.uint8)
            assert np.array_equal(mask, expected)

    def test_image_context_close(self, sample_image):
        """Check image context close."""
        ctx = ImageContext(sample_image, downscale_to=256)
        
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            
            ctx.get_mask('person')
            
            ctx.close()
            
            mock_helper.close.assert_called_once()
            assert ctx._segmentation_helper is None

    def test_validator_performance_with_image_context(self, sample_image):
        """Check validator performance with image context."""
        import time
        
        ctx = ImageContext(sample_image, downscale_to=256)
        
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_background_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            mock_helper.get_clothes_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 128
            mock_helper.get_hands_mask.return_value = np.zeros((100, 100), dtype=np.uint8)
            mock_helper.get_hair_mask.return_value = np.zeros((100, 100), dtype=np.uint8)
            mock_helper.get_items_mask.return_value = np.zeros((100, 100), dtype=np.uint8)
            
            bg_validator = BackgroundValidator({'background_enabled': True, 'background_min_mean_L': 200.0, 'background_max_var_L': 0.047})
            gs_validator = GlareShadowsValidator({'glare_shadows_enabled': True, 'glare_shadows_max_glare_pct': 0.05, 'glare_shadows_max_shadow_pct': 0.05})
            occ_validator = OcclusionValidator({'occlusion_enabled': True, 'occlusion_valid_max': 0.02, 'occlusion_unsure_max': 0.05})
            
            start_time = time.time()
            
            bg_validator.validate(ctx)
            gs_validator.validate(ctx)
            occ_validator.validate(ctx)
            
            end_time = time.time()
            execution_time = end_time - start_time
            
            assert execution_time < 1.0
            
            assert mock_helper.get_background_mask.call_count == 1
            assert mock_helper.get_clothes_mask.call_count == 1
            assert mock_helper.get_hands_mask.call_count == 1
            assert mock_helper.get_hair_mask.call_count == 1
            assert mock_helper.get_items_mask.call_count == 1
