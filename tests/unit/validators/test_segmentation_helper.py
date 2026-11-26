"""Check person, background, and body-part masks with controlled detections."""
import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from src.validators.opencv.segmentation_helper import SegmentationHelper
from tests.utils import TestImageFactory


class TestSegmentationHelper:
    """Tests for segmentation helper."""
    
    @pytest.fixture
    def helper(self):
        """Provide the helper used by the tests."""
        helper = SegmentationHelper()
        
        with patch.object(helper, '_get_selfie_segmentation') as mock_get_selfie, \
             patch.object(helper, '_get_pose') as mock_get_pose, \
             patch.object(helper, '_get_hands') as mock_get_hands:
            
            mock_selfie = Mock()
            mock_selfie.process.return_value = Mock(segmentation_mask=np.ones((512, 512)) * 0.8)
            mock_get_selfie.return_value = mock_selfie
            
            mock_pose = Mock()
            mock_pose.process.return_value = Mock(pose_landmarks=None, segmentation_mask=np.ones((512, 512)))
            mock_get_pose.return_value = mock_pose
            
            mock_hands = Mock()
            mock_hands.process.return_value = Mock(multi_hand_landmarks=None)
            mock_get_hands.return_value = mock_hands
            
            return helper
    
    @pytest.fixture
    def test_image(self):
        """Check image."""
        return TestImageFactory.create_image_array(512, 512, (200, 200, 200))
    
    def test_init(self):
        """Check initialization."""
        helper = SegmentationHelper()
        assert helper is not None
        assert hasattr(helper, '_get_selfie_segmentation')
        assert hasattr(helper, '_get_pose')
        assert hasattr(helper, '_get_hands')
    
    def test_get_person_mask(self, helper, test_image):
        """Check retrieval of person mask."""
        mock_results = Mock()
        mock_results.segmentation_mask = np.ones((512, 512)) * 0.8
        helper._get_selfie_segmentation().process = Mock(return_value=mock_results)
        
        person_mask = helper.get_person_mask(test_image)
        
        assert person_mask is not None
        assert person_mask.shape == (512, 512)
        assert person_mask.dtype == np.uint8
        assert np.all((person_mask == 0) | (person_mask == 255))
    
    def test_get_background_mask(self, helper, test_image):
        """Check retrieval of background mask."""
        mock_results = Mock()
        mock_results.segmentation_mask = np.ones((512, 512)) * 0.8
        helper._get_selfie_segmentation().process = Mock(return_value=mock_results)
        
        background_mask = helper.get_background_mask(test_image)
        
        assert background_mask is not None
        assert background_mask.shape == (512, 512)
        assert background_mask.dtype == np.uint8
    
    def test_get_clothes_mask(self, helper, test_image):
        """Check retrieval of clothes mask."""
        mock_results = Mock()
        mock_results.segmentation_mask = np.ones((512, 512)) * 0.8
        helper._get_selfie_segmentation().process = Mock(return_value=mock_results)
        
        mock_hands_results = Mock()
        mock_hands_results.multi_hand_landmarks = None
        helper._get_hands().process = Mock(return_value=mock_hands_results)
        
        clothes_mask = helper.get_clothes_mask(test_image)
        
        assert clothes_mask is not None
        assert clothes_mask.shape == (512, 512)
        assert clothes_mask.dtype == np.uint8
    
    def test_get_hands_mask_no_hands(self, helper, test_image):
        """Check the hand mask when no hand is detected."""
        mock_results = Mock()
        mock_results.multi_hand_landmarks = None
        helper._get_hands().process = Mock(return_value=mock_results)
        
        hands_mask = helper.get_hands_mask(test_image)
        
        assert hands_mask is not None
        assert hands_mask.shape == (512, 512)
        assert np.sum(hands_mask) == 0
    
    def test_get_hands_mask_with_hands(self, helper, test_image):
        """Check the mask for detected hands."""
        hand_landmarks = []
        for i in range(21):
            landmark = Mock()
            landmark.x = 0.5 + (i * 0.01)
            landmark.y = 0.5 + (i * 0.01)
            hand_landmarks.append(landmark)
        
        hand = Mock()
        hand.landmark = hand_landmarks
        
        mock_results = Mock()
        mock_results.multi_hand_landmarks = [hand]
        helper._get_hands().process = Mock(return_value=mock_results)
        
        hands_mask = helper.get_hands_mask(test_image)
        
        assert hands_mask is not None
        assert hands_mask.shape == (512, 512)
        assert np.sum(hands_mask) > 0
    
    def test_get_hair_mask(self, helper, test_image):
        """Check retrieval of hair mask."""
        hair_mask = helper.get_hair_mask(test_image)
        
        assert hair_mask is not None
        assert hair_mask.shape == (512, 512)
        assert hair_mask.dtype == np.uint8
    
    def test_get_items_mask(self, helper, test_image):
        """Check retrieval of items mask."""
        items_mask = helper.get_items_mask(test_image)
        
        assert items_mask is not None
        assert items_mask.shape == (512, 512)
        assert items_mask.dtype == np.uint8
    
    def test_get_pose_landmarks_detected(self, helper, test_image):
        """Check landmark extraction when a pose is detected."""
        landmarks = [Mock(x=0.5, y=0.5, z=0.0, visibility=0.8) for _ in range(33)]
        mock_results = Mock()
        mock_results.pose_landmarks = Mock()
        mock_results.pose_landmarks.landmark = landmarks
        mock_results.segmentation_mask = np.ones((512, 512))
        
        helper._get_pose().process = Mock(return_value=mock_results)
        
        result = helper.get_pose_landmarks(test_image)
        
        assert result['detected'] == True
        assert result['landmarks'] is not None
        assert result['segmentation_mask'] is not None
    
    def test_get_pose_landmarks_not_detected(self, helper, test_image):
        """Check landmark extraction when no pose is detected."""
        mock_results = Mock()
        mock_results.pose_landmarks = None
        
        helper._get_pose().process = Mock(return_value=mock_results)
        
        result = helper.get_pose_landmarks(test_image)
        
        assert result['detected'] == False
        assert result['landmarks'] is None
    
    def test_get_component_analysis_empty_mask(self, helper):
        """Check retrieval of component analysis empty mask."""
        empty_mask = np.zeros((512, 512), dtype=np.uint8)
        
        result = helper.get_component_analysis(empty_mask, min_area_ratio=0.02)
        
        assert result['total_components'] == 0
        assert result['valid_components'] == 0
        assert result['total_area'] == 0
        assert len(result['components']) == 0
    
    def test_get_component_analysis_with_components(self, helper):
        """Check retrieval of component analysis with components."""
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[100:200, 100:200] = 255
        mask[300:305, 300:305] = 255
        
        result = helper.get_component_analysis(mask, min_area_ratio=0.02)
        
        assert result['total_components'] >= 1
        assert result['total_area'] > 0
        assert 'components' in result
        assert isinstance(result['components'], list)
    
    def test_get_component_analysis_filters_small_components(self, helper):
        """Check retrieval of component analysis filters small components."""
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[10:15, 10:15] = 255
        mask[20:25, 20:25] = 255
        
        result = helper.get_component_analysis(mask, min_area_ratio=0.5)
        
        assert result['valid_components'] == 0
    
    def test_component_analysis_area_ratios(self, helper):
        """Check component analysis area ratios."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[25:75, 25:75] = 255
        
        result = helper.get_component_analysis(mask, min_area_ratio=0.1)
        
        assert result['total_area'] == 2500
        if len(result['components']) > 0:
            component = result['components'][0]
            assert 'area_ratio' in component
            assert 0.95 < component['area_ratio'] < 1.0


class TestSegmentationHelperIntegration:
    """Tests for segmentation helper integration."""
    
    @pytest.fixture
    def helper(self):
        """Provide the helper used by the tests."""
        helper = SegmentationHelper()
        
        with patch.object(helper, '_get_selfie_segmentation') as mock_get_selfie, \
             patch.object(helper, '_get_pose') as mock_get_pose, \
             patch.object(helper, '_get_hands') as mock_get_hands:
            
            mock_selfie = Mock()
            mock_selfie.process.return_value = Mock(segmentation_mask=np.ones((512, 512)) * 0.8)
            mock_get_selfie.return_value = mock_selfie
            
            mock_pose = Mock()
            mock_pose.process.return_value = Mock(pose_landmarks=None, segmentation_mask=np.ones((512, 512)))
            mock_get_pose.return_value = mock_pose
            
            mock_hands = Mock()
            mock_hands.process.return_value = Mock(multi_hand_landmarks=None)
            mock_get_hands.return_value = mock_hands
            
            return helper
    
    def test_full_segmentation_pipeline(self, helper):
        """Check full segmentation pipeline."""
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        image[50:200, 50:200] = [100, 100, 100]
        image[0:50, :] = [50, 50, 50]
        image[200:, :] = [240, 240, 240]
        
        with patch.object(helper, '_get_selfie_segmentation') as mock_seg, \
             patch.object(helper, '_get_hands') as mock_hands:
            
            mock_results = Mock()
            mock_results.segmentation_mask = np.ones((256, 256)) * 0.8
            mock_seg.return_value.process.return_value = mock_results
            
            mock_hands_results = Mock()
            mock_hands_results.multi_hand_landmarks = None
            mock_hands.return_value.process.return_value = mock_hands_results
            
            person_mask = helper.get_person_mask(image)
            background_mask = helper.get_background_mask(image)
            clothes_mask = helper.get_clothes_mask(image)
            hands_mask = helper.get_hands_mask(image)
            hair_mask = helper.get_hair_mask(image)
            
            assert person_mask.shape == (256, 256)
            assert background_mask.shape == (256, 256)
            assert clothes_mask.shape == (256, 256)
            assert hands_mask.shape == (256, 256)
            assert hair_mask.shape == (256, 256)
            
            assert np.sum((person_mask > 0) & (background_mask > 0)) == 0


if __name__ == "__main__":
    pytest.main([__file__, '-v'])



