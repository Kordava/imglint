"""Check cached color conversions, resizing, and masks for a request."""

import pytest
import numpy as np
import cv2
from unittest.mock import Mock, patch
from src.image_context import ImageContext


class TestImageContext:
    """Tests for image context."""

    @pytest.fixture
    def sample_image(self):
        """Provide the sample image used by the tests."""
        return np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

    @pytest.fixture
    def image_context(self, sample_image):
        """Provide the image context used by the tests."""
        return ImageContext(sample_image, downscale_to=512)

    def test_init(self, sample_image):
        """Check initialization."""
        ctx = ImageContext(sample_image, downscale_to=256)
        
        assert np.array_equal(ctx.rgb, sample_image)
        assert ctx.downscale_to == 256
        assert ctx._original_shape == sample_image.shape[:2]
        assert ctx._scale_factor == 1.0
        assert len(ctx._masks) == 0

    def test_init_without_downscale(self, sample_image):
        """Check initialization without downscale."""
        ctx = ImageContext(sample_image)
        
        assert ctx.downscale_to is None
        assert np.array_equal(ctx.rgb, sample_image)

    def test_get_gray_lazy_loading(self, image_context, sample_image):
        """Check retrieval of gray lazy loading."""
        gray1 = image_context.get_gray()
        assert gray1.shape == sample_image.shape[:2]
        assert len(gray1.shape) == 2
        
        gray2 = image_context.get_gray()
        assert np.array_equal(gray1, gray2)
        assert gray1 is gray2

    def test_get_lab_lazy_loading(self, image_context, sample_image):
        """Check retrieval of LAB lazy loading."""
        lab1 = image_context.get_lab()
        assert lab1.shape == sample_image.shape
        assert len(lab1.shape) == 3
        
        lab2 = image_context.get_lab()
        assert np.array_equal(lab1, lab2)
        assert lab1 is lab2

    def test_get_hsv_lazy_loading(self, image_context, sample_image):
        """Check retrieval of HSV lazy loading."""
        hsv1 = image_context.get_hsv()
        assert hsv1.shape == sample_image.shape
        assert len(hsv1.shape) == 3
        
        hsv2 = image_context.get_hsv()
        assert np.array_equal(hsv1, hsv2)
        assert hsv1 is hsv2

    def test_get_downscaled_no_downscale(self, sample_image):
        """Check the resized image when downscaling is disabled."""
        ctx = ImageContext(sample_image)
        downscaled = ctx.get_downscaled()
        
        assert np.array_equal(downscaled, sample_image)
        assert ctx._scale_factor == 1.0

    def test_get_downscaled_with_downscale(self, sample_image):
        """Check the resized image when downscaling is enabled."""
        ctx = ImageContext(sample_image, downscale_to=50)
        downscaled = ctx.get_downscaled()
        
        assert downscaled.shape != sample_image.shape
        assert max(downscaled.shape[:2]) <= 50
        assert ctx._scale_factor < 1.0

    def test_get_downscaled_lazy_loading(self, image_context):
        """Check retrieval of downscaled lazy loading."""
        down1 = image_context.get_downscaled()
        
        down2 = image_context.get_downscaled()
        assert np.array_equal(down1, down2)
        assert down1 is down2

    def test_get_downscaled_for_metrics(self, image_context):
        """Check retrieval of downscaled for metrics."""
        for metric_type in ['background', 'contrast', 'glare_shadows', 'occlusion', 'anatomy', 'general']:
            result = image_context.get_downscaled_for_metrics(metric_type)
            expected = image_context.get_downscaled()
            assert np.array_equal(result, expected)

    def test_get_mask_lazy_loading(self, image_context):
        """Check retrieval of mask lazy loading."""
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_person_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            
            mask1 = image_context.get_mask('person')
            assert mask1.shape == (100, 100)
            
            mask2 = image_context.get_mask('person')
            assert np.array_equal(mask1, mask2)
            assert mask1 is mask2
            
            mock_helper.get_person_mask.assert_called_once()

    def test_get_mask_unknown_mask(self, image_context):
        """Check retrieval of mask unknown mask."""
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            
            mask = image_context.get_mask('unknown_mask')
            expected = np.zeros((100, 100), dtype=np.uint8)
            assert np.array_equal(mask, expected)

    def test_get_mask_error_handling(self, image_context):
        """Check retrieval of mask error handling."""
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_person_mask.side_effect = Exception("Test error")
            
            mask = image_context.get_mask('person')
            expected = np.zeros((100, 100), dtype=np.uint8)
            assert np.array_equal(mask, expected)

    def test_get_blurred_lazy_loading(self, image_context):
        """Check retrieval of blurred lazy loading."""
        blurred1 = image_context.get_blurred((5, 5), 1.0)
        assert blurred1.shape == (100, 100)
        
        blurred2 = image_context.get_blurred((5, 5), 1.0)
        assert np.array_equal(blurred1, blurred2)
        assert blurred1 is blurred2

    def test_get_blurred_different_params(self, image_context):
        """Check retrieval of blurred different params."""
        blurred1 = image_context.get_blurred((5, 5), 1.0)
        blurred2 = image_context.get_blurred((3, 3), 0.5)
        blurred3 = image_context.get_blurred((5, 5), 1.0)
        
        assert not np.array_equal(blurred1, blurred2)
        assert np.array_equal(blurred1, blurred3)
        assert blurred1 is blurred3

    def test_get_roi_mask(self, image_context):
        """Check retrieval of ROI mask."""
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_person_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            mock_helper.get_clothes_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 128
            
            roi_mask = image_context.get_roi_mask('person', 'clothes')
            
            expected = cv2.bitwise_and(
                np.ones((100, 100), dtype=np.uint8) * 255,
                np.ones((100, 100), dtype=np.uint8) * 128
            )
            assert np.array_equal(roi_mask, expected)

    def test_get_roi_analysis_image(self, image_context):
        """Check retrieval of ROI analysis image."""
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_clothes_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            
            image, mask = image_context.get_roi_analysis_image('clothes', 'glare_shadows')
            
            assert image.shape == image_context.get_downscaled().shape
            assert mask.shape == image.shape[:2]
            assert np.array_equal(mask, np.ones(mask.shape, dtype=np.uint8) * 255)

    def test_get_roi_analysis_image_mask_scaling(self, sample_image):
        """Check retrieval of ROI analysis image mask scaling."""
        ctx = ImageContext(sample_image, downscale_to=50)
        
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_clothes_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            
            image, mask = ctx.get_roi_analysis_image('clothes', 'glare_shadows')
            
            assert mask.shape == image.shape[:2]
            assert mask.shape != (100, 100)

    def test_scale_metric_area(self, image_context):
        """Check scale metric area."""
        image_context._scale_factor = 0.5
        
        original_area = 100.0
        scaled_area = image_context.scale_metric(original_area, 'area')
        expected = original_area / (0.5 ** 2)  # 100 / 0.25 = 400
        assert scaled_area == expected

    def test_scale_metric_length(self, image_context):
        """Check scale metric length."""
        image_context._scale_factor = 0.5
        
        original_length = 100.0
        scaled_length = image_context.scale_metric(original_length, 'length')
        expected = original_length / 0.5  # 100 / 0.5 = 200
        assert scaled_length == expected

    def test_scale_metric_density(self, image_context):
        """Check scale metric density."""
        image_context._scale_factor = 0.5
        
        original_density = 100.0
        scaled_density = image_context.scale_metric(original_density, 'density')
        assert scaled_density == original_density

    def test_scale_metric_unknown_type(self, image_context):
        """Check scale metric unknown type."""
        image_context._scale_factor = 0.5
        
        original_value = 100.0
        scaled_value = image_context.scale_metric(original_value, 'unknown')
        assert scaled_value == original_value

    def test_get_pose_landmarks(self, image_context):
        """Check retrieval of pose landmarks."""
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_pose_landmarks.return_value = {'detected': True, 'landmarks': []}
            
            result = image_context.get_pose_landmarks()
            
            assert result == {'detected': True, 'landmarks': []}
            assert image_context.get_pose_landmarks() is result
            mock_helper.get_pose_landmarks.assert_called_once_with(image_context.rgb)
            image_context.close()
            mock_helper.close.assert_called_once()

    def test_get_component_analysis(self, image_context):
        """Check retrieval of component analysis."""
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_component_analysis.return_value = {'total_components': 5}
            
            mask = np.ones((100, 100), dtype=np.uint8)
            with patch.object(image_context, 'get_mask', return_value=mask) as get_mask:
                result = image_context.get_component_analysis('person', 0.02)
                assert image_context.get_component_analysis('person', 0.02) is result

            assert result == {'total_components': 5}
            get_mask.assert_called_once_with('person')
            mock_helper.get_component_analysis.assert_called_once_with(mask, 0.02)
            image_context.close()
            mock_helper.close.assert_called_once()

    def test_close(self, image_context):
        """Check close."""
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            
            image_context.get_mask('person')
            
            image_context.close()
            
            mock_helper.close.assert_called_once()
            assert image_context._segmentation_helper is None

    def test_repr(self, image_context):
        """Check repr."""
        repr_str = repr(image_context)
        assert 'ImageContext' in repr_str
        assert 'shape=(100, 100, 3)' in repr_str
        assert 'scale_factor=1.000' in repr_str

    def test_caching_behavior(self, image_context):
        """Check caching behavior."""
        with patch('src.validators.opencv.segmentation_helper.SegmentationHelper') as mock_helper_class:
            mock_helper = Mock()
            mock_helper_class.return_value = mock_helper
            mock_helper.get_person_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 255
            
            mask1 = image_context.get_mask('person')
            
            mask2 = image_context.get_mask('person')
            
            mock_helper.get_clothes_mask.return_value = np.ones((100, 100), dtype=np.uint8) * 128
            mask3 = image_context.get_mask('clothes')
            
            assert mock_helper.get_person_mask.call_count == 1
            assert mock_helper.get_clothes_mask.call_count == 1
            
            assert mask1 is mask2
            assert mask1 is not mask3

    def test_different_image_sizes(self):
        """Check different image sizes."""
        sizes = [(50, 50), (100, 100), (200, 150), (300, 200)]
        
        for h, w in sizes:
            image = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
            ctx = ImageContext(image, downscale_to=100)
            
            gray = ctx.get_gray()
            lab = ctx.get_lab()
            hsv = ctx.get_hsv()
            downscaled = ctx.get_downscaled()
            
            assert gray.shape == (h, w)
            assert lab.shape == (h, w, 3)
            assert hsv.shape == (h, w, 3)
            
            if max(h, w) > 100:
                assert max(downscaled.shape[:2]) <= 100
            else:
                assert np.array_equal(downscaled, image)

    def test_memory_efficiency(self, image_context):
        """Check memory efficiency."""
        gray = image_context.get_gray()
        lab = image_context.get_lab()
        hsv = image_context.get_hsv()
        downscaled = image_context.get_downscaled()
        
        assert gray is not None
        assert lab is not None
        assert hsv is not None
        assert downscaled is not None
        
        assert gray is image_context.get_gray()
        assert lab is image_context.get_lab()
        assert hsv is image_context.get_hsv()
        assert downscaled is image_context.get_downscaled()
