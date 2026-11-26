"""Check pose and hand analysis and anatomy verdicts."""
import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from src.validators.mediapipe.anatomy_validator import AnatomyValidator
from tests.utils import TestImageFactory


class TestAnatomyValidator:
    """Tests for anatomy validator."""
    
    @pytest.fixture
    def validator_config(self):
        """Provide the validator config used by the tests."""
        return {
            'anatomy_strict': False,
            'pose_confidence_threshold': 0.7,
            'hands_confidence_threshold': 0.7
        }
    
    @pytest.fixture
    def validator(self, validator_config):
        """Provide the validator used by the tests."""
        return AnatomyValidator(validator_config)
    
    @pytest.fixture
    def test_image(self):
        """Check image."""
        return TestImageFactory.create_image_array(512, 512, (200, 200, 200))
    
    def test_init(self, validator_config):
        """Check initialization."""
        validator = AnatomyValidator(validator_config)
        assert validator is not None
        assert validator.anatomy_strict == False
        assert validator.pose_confidence_threshold == 0.7
        assert validator.hands_confidence_threshold == 0.7
        assert hasattr(validator, '_pose')
        assert hasattr(validator, '_hands')
    
    def test_init_with_strict_mode(self):
        """Check initialization with strict mode."""
        config = {'anatomy_strict': True}
        validator = AnatomyValidator(config)
        assert validator.anatomy_strict == True
    
    def test_validate_with_pose_detected(self, validator, test_image):
        """Check validation: with pose detected."""
        with patch.object(validator, '_analyze_pose') as mock_pose, \
             patch.object(validator, '_analyze_hands') as mock_hands, \
             patch.object(validator, '_check_symmetry') as mock_symmetry:
            
            mock_pose.return_value = {
                'detected': True,
                'confidence': 0.9,
                'landmarks': []
            }
            mock_hands.return_value = {
                'detected': True,
                'count': 2,
                'landmarks': []
            }
            mock_symmetry.return_value = 0.95
            
            status, metrics = validator.validate(test_image)
            
            assert status in ["Valid", "Invalid", "Unsure"]
            assert 'pose_detected' in metrics
            assert 'pose_confidence' in metrics
            assert 'hands_detected' in metrics
            assert 'hands_count' in metrics
            assert 'symmetry_score' in metrics
    
    def test_validate_without_pose(self, validator, test_image):
        """Check validation: without pose."""
        with patch.object(validator, '_analyze_pose') as mock_pose, \
             patch.object(validator, '_analyze_hands') as mock_hands, \
             patch.object(validator, '_check_symmetry') as mock_symmetry:
            
            mock_pose.return_value = {
                'detected': False,
                'confidence': 0.0,
                'landmarks': []
            }
            mock_hands.return_value = {
                'detected': False,
                'count': 0,
                'landmarks': []
            }
            mock_symmetry.return_value = 0.0
            
            status, metrics = validator.validate(test_image)
            
            if not validator.anatomy_strict:
                assert status == "Valid"
            assert metrics['pose_detected'] == False
            assert metrics['hands_detected'] == False
    
    def test_validate_with_hands(self, validator, test_image):
        """Check validation: with hands."""
        with patch.object(validator, '_analyze_pose') as mock_pose, \
             patch.object(validator, '_analyze_hands') as mock_hands, \
             patch.object(validator, '_check_symmetry') as mock_symmetry:
            
            mock_pose.return_value = {
                'detected': True,
                'confidence': 0.9,
                'landmarks': []
            }
            mock_hands.return_value = {
                'detected': True,
                'count': 2,
                'landmarks': []
            }
            mock_symmetry.return_value = 0.95
            
            status, metrics = validator.validate(test_image)
            
            assert metrics['hands_detected'] == True
            assert metrics['hands_count'] == 2
    
    def test_check_symmetry(self, validator, test_image):
        """Check check symmetry."""
        landmarks = []
        for i in range(33):
            landmark = Mock()
            landmark.x = 0.5
            landmark.y = 0.5
            landmark.z = 0.0
            landmark.visibility = 0.8
            landmarks.append(landmark)
        
        landmarks[11].y = 0.3  # LEFT_SHOULDER
        landmarks[12].y = 0.3  # RIGHT_SHOULDER
        landmarks[23].y = 0.7  # LEFT_HIP
        landmarks[24].y = 0.7  # RIGHT_HIP
        
        pose_results = {
            'detected': True,
            'landmarks': landmarks,
            'confidence': 0.8
        }
        
        symmetry_score = validator._check_symmetry(pose_results)
        
        assert isinstance(symmetry_score, float)
        assert 0.0 <= symmetry_score <= 1.0
        assert symmetry_score > 0.9
    
    def test_check_asymmetry(self, validator):
        """Check check asymmetry."""
        landmarks = []
        for i in range(33):
            landmark = Mock()
            landmark.x = 0.5
            landmark.y = 0.5
            landmark.z = 0.0
            landmark.visibility = 0.8
            landmarks.append(landmark)
        
        landmarks[11].y = 0.2
        landmarks[12].y = 0.4
        landmarks[23].y = 0.7  # LEFT_HIP
        landmarks[24].y = 0.7  # RIGHT_HIP
        
        pose_results = {
            'detected': True,
            'landmarks': landmarks,
            'confidence': 0.8
        }
        
        symmetry_score = validator._check_symmetry(pose_results)
        
        assert symmetry_score < 0.95
    
    def test_determine_status_non_strict(self, validator):
        """Check determine status non strict."""
        validator.anatomy_strict = False
        
        pose_results = {'detected': True, 'confidence': 0.8}
        hands_results = {'detected': True, 'count': 2, 'landmarks': []}
        symmetry_score = 0.75
        
        status = validator._determine_status(pose_results, hands_results, symmetry_score)
        
        assert status == "Valid"
    
    def test_determine_status_strict_mode(self, validator):
        """Check determine status strict mode."""
        validator.anatomy_strict = True
        
        pose_results = {'detected': True, 'confidence': 0.85}
        hands_results = {'detected': True, 'count': 2, 'landmarks': []}
        symmetry_score = 0.8
        
        status = validator._determine_status(pose_results, hands_results, symmetry_score)
        
        assert status == "Valid"
    
    def test_determine_status_strict_no_pose(self, validator):
        """Check determine status strict no pose."""
        validator.anatomy_strict = True
        
        pose_results = {'detected': False, 'confidence': 0.0}
        hands_results = {'detected': False, 'count': 0, 'landmarks': None}
        symmetry_score = 0.0
        
        status = validator._determine_status(pose_results, hands_results, symmetry_score)
        
        assert status == "Invalid"
    
    def test_determine_status_strict_low_confidence(self, validator):
        """Check determine status strict low confidence."""
        validator.anatomy_strict = True
        
        pose_results = {'detected': True, 'confidence': 0.5}
        hands_results = {'detected': False, 'count': 0, 'landmarks': None}
        symmetry_score = 0.6
        
        status = validator._determine_status(pose_results, hands_results, symmetry_score)
        
        assert status == "Unsure"
    
    def test_determine_status_strict_low_symmetry(self, validator):
        """Check determine status strict low symmetry."""
        validator.anatomy_strict = True
        
        pose_results = {'detected': True, 'confidence': 0.85}
        hands_results = {'detected': False, 'count': 0, 'landmarks': None}
        symmetry_score = 0.3
        
        status = validator._determine_status(pose_results, hands_results, symmetry_score)
        
        assert status == "Unsure"
    
    def test_determine_status_strict_too_many_hands(self, validator):
        """Check determine status strict too many hands."""
        validator.anatomy_strict = True
        
        pose_results = {'detected': True, 'confidence': 0.85}
        hands_results = {'detected': True, 'count': 3, 'landmarks': []}
        symmetry_score = 0.8
        
        status = validator._determine_status(pose_results, hands_results, symmetry_score)
        
        assert status == "Invalid"
    
    def test_validate_error_handling(self, validator):
        """Check validation: error handling."""
        invalid_image = np.array([1, 2, 3])
        
        status, metrics = validator.validate(invalid_image)
        
        assert status == "Invalid"
        assert 'error' in metrics
    
    def test_validate_metrics_types(self, validator, test_image):
        """Check validation: metrics types."""
        with patch.object(validator, '_get_pose') as mock_get_pose, \
             patch.object(validator, '_get_hands') as mock_get_hands:
            
            mock_pose_results = Mock()
            mock_pose_results.pose_landmarks = None
            mock_pose = Mock()
            mock_pose.process.return_value = mock_pose_results
            mock_get_pose.return_value = mock_pose
            
            mock_hands_results = Mock()
            mock_hands_results.multi_hand_landmarks = None
            mock_hands = Mock()
            mock_hands.process.return_value = mock_hands_results
            mock_get_hands.return_value = mock_hands
            
            status, metrics = validator.validate(test_image)
            
            assert isinstance(metrics['pose_detected'], bool)
            assert isinstance(metrics['pose_confidence'], float)
            assert isinstance(metrics['hands_detected'], bool)
            assert isinstance(metrics['hands_count'], int)
            assert isinstance(metrics['symmetry_score'], float)
            assert isinstance(metrics['anatomy_strict'], bool)


if __name__ == "__main__":
    pytest.main([__file__, '-v'])
