"""Check occlusion edge cases, masks, and optional evidence."""
import pytest
import numpy as np
from contextlib import closing
from unittest.mock import Mock

from src.image_context import ImageContext
from src.validators.opencv.occlusion_validator import OcclusionValidator
from src.validators.opencv.segmentation_helper import SegmentationHelper
from tests.utils import TestImageFactory


class TestOcclusionValidatorExtended:
    """Tests for occlusion validator extended."""
    
    @pytest.fixture
    def validator_config(self):
        """Provide the validator config used by the tests."""
        return {
            'occlusion_valid_max': 0.02,
            'occlusion_unsure_max': 0.05,
            'occlusion_min_component_area_ratio': 0.02,
            'occlusion_edge_ignore_ratio': 0.01
        }
    
    @pytest.fixture
    def validator(self, validator_config):
        return OcclusionValidator(validator_config)

    @pytest.fixture
    def masks(self, monkeypatch, test_image):
        """Expose the mask producer while keeping ImageContext and the validator real."""
        producer = Mock(spec=SegmentationHelper)
        shape = test_image.shape[:2]
        producer.get_clothes_mask.side_effect = lambda image: np.full(image.shape[:2], 255, dtype=np.uint8)
        for name in ('hands', 'hair', 'items'):
            getattr(producer, f'get_{name}_mask').return_value = np.zeros(shape, dtype=np.uint8)
        monkeypatch.setattr(
            'src.validators.opencv.segmentation_helper.SegmentationHelper',
            lambda: producer,
        )
        return producer

    @pytest.fixture
    def test_image(self):
        return TestImageFactory.create_image_array(100, 100, (200, 200, 200))

    def test_init_with_new_params(self, validator_config):
        """Check initialization with the new settings."""
        validator = OcclusionValidator(validator_config)
        
        assert validator.valid_max == 0.02
        assert validator.unsure_max == 0.05
        assert validator.min_component_area_ratio == 0.02
        assert validator.edge_ignore_ratio == 0.01
        assert hasattr(validator, 'segmentation_helper')
    
    def test_validate_with_component_analysis(self, masks, validator, test_image):
        masks.get_hands_mask.return_value[30:40, 30:40] = 255
        masks.get_items_mask.return_value[40:50, 40:50] = 255

        status, metrics = validator.validate(test_image)

        assert status == "Unsure"
        assert metrics['valid_components'] == metrics['total_components'] == 2

    def test_validate_with_hands_occlusion(self, masks, validator, test_image):
        masks.get_hands_mask.return_value[10:30, 10:30] = 255

        status, metrics = validator.validate(test_image)

        assert status == "Unsure"
        assert metrics['occlusion_pct'] == metrics['hands_pct'] == pytest.approx(400 / 9604 * 100)
        assert metrics['hair_pct'] == metrics['items_pct'] == 0.0

    def test_calculate_occlusion_percentage(self, validator):
        """Check calculation of occlusion percentage."""
        clothes_mask = np.ones((100, 100), dtype=np.uint8) * 255
        occlusion_mask = np.zeros((100, 100), dtype=np.uint8)
        occlusion_mask[0:25, 0:25] = 255
        
        pct = validator._calculate_occlusion_percentage(clothes_mask, occlusion_mask)
        
        assert 6.0 < pct < 7.0
    
    def test_calculate_occlusion_percentage_empty_clothes(self, validator):
        """Check occlusion coverage when the clothing mask is empty."""
        clothes_mask = np.zeros((100, 100), dtype=np.uint8)
        occlusion_mask = np.ones((100, 100), dtype=np.uint8) * 255
        
        pct = validator._calculate_occlusion_percentage(clothes_mask, occlusion_mask)
        
        assert pct == 0.0
    
    def test_calculate_occlusion_percentage_full_occlusion(self, validator):
        """Check occlusion coverage when clothing is fully obscured."""
        clothes_mask = np.ones((100, 100), dtype=np.uint8) * 255
        occlusion_mask = np.ones((100, 100), dtype=np.uint8) * 255
        
        pct = validator._calculate_occlusion_percentage(clothes_mask, occlusion_mask)
        
        assert pct == 100.0
    
    def test_analyze_occlusion_components_edge_ignore(self, masks, validator, test_image):
        clothes = np.full((100, 100), 128, dtype=np.uint8)
        masks.get_clothes_mask.side_effect = None
        masks.get_clothes_mask.return_value = clothes
        masks.get_hands_mask.return_value[:2, :] = 64
        with closing(ImageContext(test_image)) as ctx:
            status, metrics = validator.validate(ctx)
            assert status == "Valid"
            assert metrics['occlusion_pct'] == pytest.approx(98 / 9604 * 100)
            assert np.all(ctx.get_mask('clothes') == 128)
            masks.get_clothes_mask.assert_called_once()

    def test_analyze_occlusion_components_union(self, masks, validator, test_image):
        masks.get_hands_mask.return_value[10:20, 10:20] = 255
        masks.get_hair_mask.return_value[10:20, 15:25] = 255
        masks.get_items_mask.return_value[30:40, 30:40] = 255

        status, metrics = validator.validate(test_image)

        assert status == "Unsure"
        assert metrics['occlusion_pct'] == pytest.approx(250 / 9604 * 100)
        for name in ('hands_pct', 'hair_pct', 'items_pct'):
            assert metrics[name] == pytest.approx(100 / 9604 * 100)

    def test_determine_status_bins(self, validator):
        """Check determine status bins."""
        # Valid: 0-2%
        status = validator._determine_status(1.5)
        assert status == "Valid"
        
        # Unsure: 2-5%
        status = validator._determine_status(3.0)
        assert status == "Unsure"
        
        # Invalid: >5%
        status = validator._determine_status(7.0)
        assert status == "Invalid"
    
    def test_determine_status_boundaries(self, validator):
        """Check determine status boundaries."""
        status = validator._determine_status(2.0)
        assert status == "Valid"
        
        status = validator._determine_status(2.01)
        assert status == "Unsure"
        
        status = validator._determine_status(5.0)
        assert status == "Unsure"
        
        status = validator._determine_status(5.01)
        assert status == "Invalid"
    
    def test_validate_metrics_types(self, masks, validator, test_image):
        """Check validation: metrics types."""
        status, metrics = validator.validate(test_image)
        
        assert isinstance(metrics['occlusion_pct'], float)
        assert isinstance(metrics['hands_pct'], float)
        assert isinstance(metrics['hair_pct'], float)
        assert isinstance(metrics['items_pct'], float)
        assert isinstance(metrics['valid_components'], int)
        assert isinstance(metrics['total_components'], int)
    
    def test_validate_metrics_ranges(self, masks, validator, test_image):
        """Check validation: metrics ranges."""
        status, metrics = validator.validate(test_image)
        
        assert 0 <= metrics['occlusion_pct'] <= 100
        assert 0 <= metrics['hands_pct'] <= 100
        assert 0 <= metrics['hair_pct'] <= 100
        assert 0 <= metrics['items_pct'] <= 100
        assert metrics['valid_components'] >= 0
        assert metrics['total_components'] >= 0

    @pytest.mark.parametrize("clothes_rows, edge_ratio", [(0, 0.01), (1, 0.01), (2, 0.02)])
    def test_validate_without_measurable_roi(self, masks, test_image, clothes_rows, edge_ratio):
        clothes = np.zeros((100, 100), dtype=np.uint8)
        clothes[:clothes_rows, :] = 255
        masks.get_clothes_mask.side_effect = None
        masks.get_clothes_mask.return_value = clothes
        validator = OcclusionValidator({'occlusion_edge_ignore_ratio': edge_ratio})

        status, metrics = validator.validate(test_image)

        assert status == "Unsure"
        assert metrics['reason']
        assert not {'occlusion_pct', 'hands_pct', 'hair_pct', 'items_pct'} & metrics.keys()
        masks.get_hands_mask.assert_not_called()

    def test_validate_when_roi_disappears_after_resize(self, masks, validator, test_image):
        clothes = np.zeros((100, 100), dtype=np.uint8)
        clothes[1::2, :] = 255
        masks.get_clothes_mask.side_effect = None
        masks.get_clothes_mask.return_value = clothes

        with closing(ImageContext(test_image, downscale_to=50)) as ctx:
            status, metrics = validator.validate(ctx)

        assert status == "Unsure"
        assert 'resizing' in metrics['reason']
        assert 'occlusion_pct' not in metrics
        masks.get_hands_mask.assert_not_called()

    def test_validate_after_resize(self, masks, validator, test_image):
        masks.get_hands_mask.return_value[::2, 0] = 255
        masks.get_hair_mask.return_value[1::2, :] = 255
        with closing(ImageContext(test_image, downscale_to=50)) as ctx:
            status, metrics = validator.validate(ctx)

        assert status == "Valid"
        assert metrics['occlusion_pct'] == metrics['hands_pct'] == 2.0
        assert metrics['hair_pct'] == 0.0
        assert metrics['total_components'] == 1

    def test_validate_after_cached_mask_failure(self, masks, validator, test_image):
        masks.get_clothes_mask.side_effect = RuntimeError("mask producer failed")
        with closing(ImageContext(test_image)) as ctx:
            fallback = ctx.get_mask('clothes')
            assert not np.any(fallback)
            assert ctx.get_mask('clothes') is fallback
            masks.get_clothes_mask.assert_called_once()

            assert validator.validate(ctx) == ("Invalid", {'error': 'mask producer failed'})
            assert masks.get_clothes_mask.call_count == 2
            assert ctx.get_mask('clothes') is fallback
            masks.get_hands_mask.assert_not_called()

            masks.get_clothes_mask.side_effect = None
            clothes = np.full((100, 100), 255, dtype=np.uint8)
            masks.get_clothes_mask.return_value = clothes
            status, metrics = validator.validate(ctx)
            assert status == "Valid"
            assert metrics['occlusion_pct'] == 0.0
            assert ctx.get_mask('clothes') is clothes
            assert masks.get_clothes_mask.call_count == 3

    @pytest.mark.parametrize("name, shape", [('clothes', (100, 100, 1)), ('hair', (99, 100))])
    def test_validate_with_malformed_mask(self, masks, validator, test_image, name, shape):
        get_mask = getattr(masks, f'get_{name}_mask')
        get_mask.side_effect = None
        get_mask.return_value = np.zeros(shape, dtype=np.uint8)

        status, metrics = validator.validate(test_image)

        assert (status, metrics) == (
            "Invalid", {'error': f'{name} mask must match the image height and width'}
        )

    def test_validate_disabled(self, masks, test_image):
        validator = OcclusionValidator({'occlusion_enabled': False})

        assert validator.validate(test_image) == ("Valid", {
            'occlusion_pct': 0.0,
            'hands_pct': 0.0,
            'hair_pct': 0.0,
            'items_pct': 0.0,
            'evidence_url': None,
        })
        assert not masks.mock_calls


if __name__ == "__main__":
    pytest.main([__file__, '-v'])



