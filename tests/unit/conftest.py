"""Supply synthetic images, configuration, and MediaPipe doubles for unit tests."""
import pytest
from unittest.mock import Mock, patch
from src.config.config import Config
from tests.utils import TestImageFactory, TestDataFactory, TestAssertions, TestUtils, TestAssertionUtils

__all__ = ['TestImageFactory', 'TestDataFactory', 'TestAssertions', 'TestUtils', 'TestAssertionUtils']

@pytest.fixture(scope="session")
def config():
    """Provide the configured validation settings."""
    return Config()

@pytest.fixture(scope="session")
def test_config():
    """Check config."""
    return Config()

@pytest.fixture(scope="function")
def validation_service(config):
    """Provide a validation service using the test configuration."""
    with patch('mediapipe.solutions.pose.Pose'), \
         patch('mediapipe.solutions.hands.Hands'), \
         patch('mediapipe.solutions.selfie_segmentation.SelfieSegmentation'):
        
        from src.validation_service import ValidationService
        service = ValidationService(config, artifacts=None)
        yield service

@pytest.fixture
def temp_files():
    """Track temporary paths for cleanup after the test."""
    files = []
    yield files
    for f in files:
        if f and TestUtils.file_exists(f):
            TestUtils.delete_file(f)

@pytest.fixture(scope="session")
def validator_config():
    """Provide the validator config used by the tests."""
    return {
        'background_min_mean_L': 200.0,
        'background_max_var_L': 0.047,
        'contrast_delta_mu_L': 0.30,
        'glare_shadows_max_glare_pct': 0.05,
        'glare_shadows_max_shadow_pct': 0.05,
        'occlusion_valid_max': 0.02,
        'occlusion_unsure_max': 0.05,
        'anatomy_strict': False,
        'min_component_area_ratio': 0.02,
        'edge_ignore_ratio': 0.01
    }

@pytest.fixture
def test_image():
    """Check image."""
    return TestImageFactory.create_image_array(512, 512, (200, 200, 200))

@pytest.fixture
def test_image_bytes():
    """Check image bytes."""
    return TestImageFactory.create_image_bytes(512, 512, (200, 200, 200))

@pytest.fixture(scope="session")
def small_test_image():
    """Provide the small test image used by the tests."""
    return TestImageFactory.create_image_array(256, 256, (200, 200, 200))

@pytest.fixture(scope="session")
def medium_test_image():
    """Provide the medium test image used by the tests."""
    return TestImageFactory.create_image_array(512, 512, (200, 200, 200))

@pytest.fixture(scope="session")
def large_test_image():
    """Provide the large test image used by the tests."""
    return TestImageFactory.create_image_array(1024, 1024, (200, 200, 200))

@pytest.fixture(scope="session")
def mock_mediapipe():
    """Replace MediaPipe inference with controlled test doubles."""
    with patch('mediapipe.solutions.pose.Pose') as mock_pose, \
         patch('mediapipe.solutions.hands.Hands') as mock_hands, \
         patch('mediapipe.solutions.selfie_segmentation.SelfieSegmentation') as mock_selfie:
        yield {
            'pose': mock_pose,
            'hands': mock_hands,
            'selfie_segmentation': mock_selfie,
            'pose_seg': mock_pose,
            'hands_seg': mock_hands
        }

def pytest_configure(config):
    config.addinivalue_line("markers", "unit_test: mark test as a unit test")
    config.addinivalue_line("markers", "performance_test(timeout): mark test as a performance test with a timeout in seconds")
    config.addinivalue_line("markers", "slow_test: mark test as slow (may be skipped in fast runs)")
