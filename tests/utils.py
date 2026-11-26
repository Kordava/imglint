"""Image factories, assertions, and resource helpers shared by tests."""
import os
import tempfile
import time
import contextlib
from typing import List, Optional, Tuple, Any, Dict
from unittest.mock import Mock, patch, MagicMock
import numpy as np
from PIL import Image
import io


class TestImageFactory:
    """Tests for image factory."""
    @staticmethod
    def create_image_array(width=100, height=100, color=(240, 240, 240), dtype=np.uint8) -> np.ndarray:
        """Create image array."""
        return np.full((height, width, 3), color, dtype=dtype)

    @staticmethod
    def create_image_bytes(width=100, height=100, color=(255, 255, 255), format='JPEG') -> bytes:
        """Create image bytes."""
        image = Image.new('RGB', (width, height), color)
        img_bytes = io.BytesIO()
        image.save(img_bytes, format=format)
        return img_bytes.getvalue()

    @staticmethod
    def create_gradient_image(width=100, height=100) -> np.ndarray:
        """Create gradient image."""
        gradient = np.zeros((height, width, 3), dtype=np.uint8)
        for i in range(height):
            value = min(200 + i, 255)
            gradient[i, :] = [value, value, value]
        return gradient.astype(np.uint8)

    @staticmethod
    def create_image_with_object(width=100, height=100, background_color=(240, 240, 240), object_color=(50, 50, 50), object_size=0.3) -> np.ndarray:
        """Create image with object."""
        image = TestImageFactory.create_image_array(width, height, background_color)
        obj_h = int(height * object_size)
        obj_w = int(width * object_size)
        start_h = (height - obj_h) // 2
        start_w = (width - obj_w) // 2
        image[start_h:start_h + obj_h, start_w:start_w + obj_w] = object_color
        return image

    @staticmethod
    def create_image_file(width=100, height=100, color=(255, 255, 255), temp_files=None) -> str:
        """Create image file."""
        image = Image.new('RGB', (width, height), color)
        temp_fd, temp_path = tempfile.mkstemp(suffix='.jpg', prefix='test_image_')
        os.close(temp_fd)
        if temp_files is not None:
            temp_files.append(temp_path)
        image.save(temp_path, format='JPEG')
        return temp_path

    @staticmethod
    def create_image_with_objects(width=100, height=100, background_color=(240, 240, 240), object_color=(50, 50, 50), object_size=0.3) -> np.ndarray:
        """Create image with objects."""
        return TestImageFactory.create_image_with_object(width, height, background_color, object_color, object_size)


class TestDataFactory:
    """Tests for data factory."""
    @staticmethod
    def create_mock_config(overrides: Dict[str, Any] = None) -> Dict[str, Any]:
        """Create mock config."""
        base_config = {
            'background_min_mean_L': 200.0,
            'background_max_var_L': 0.047,
            'contrast_delta_mu_L': 0.30,
            'glare_shadows_max_glare_pct': 0.05,
            'glare_shadows_max_shadow_pct': 0.05,
            'occlusion_valid_max': 0.02,
            'occlusion_unsure_max': 0.05,
            'downscale_to': 1024,
            'max_processing_time_ms': 300,
            'max_file_size_mb': 16,
            'log_level': 'INFO'
        }
        if overrides:
            TestUtils.deep_merge_dicts(base_config, overrides)
        return base_config


class TestAssertions:
    """Tests for assertions."""
    @staticmethod
    def assert_valid_status(status: str):
        """Assert valid status."""
        assert status in ["Valid", "Invalid", "Unsure"]

    @staticmethod
    def assert_overall_status(status: str):
        """Assert overall status."""
        TestAssertions.assert_valid_status(status)

    @staticmethod
    def assert_metrics_valid(metrics: Dict[str, Any], expected_keys: List[str] = None):
        """Assert metrics valid."""
        assert isinstance(metrics, dict)
        if expected_keys:
            for key in expected_keys:
                assert key in metrics

    @staticmethod
    def assert_error_in_metrics(metrics: Dict[str, Any], error_message_part: str = None):
        """Assert error in metrics."""
        assert 'error' in metrics
        if error_message_part:
            assert error_message_part in metrics['error']


class TestUtils:
    """Tests for utils."""
    
    @staticmethod
    def create_temp_file(suffix: str = '.tmp', prefix: str = 'test_', 
                        content: Optional[bytes] = None) -> str:
        """Create temp file."""
        fd, path = tempfile.mkstemp(suffix=suffix, prefix=prefix)
        if content:
            os.write(fd, content)
        os.close(fd)
        return path
    
    @staticmethod
    def cleanup_files(file_paths: List[str]):
        """Remove temporary files left by the test."""
        for file_path in file_paths:
            if os.path.exists(file_path):
                os.remove(file_path)
    
    @staticmethod
    def file_exists(path: str) -> bool:
        """Check whether the test file exists."""
        return os.path.exists(path)
    
    @staticmethod
    def delete_file(path: str):
        """Delete file."""
        if os.path.exists(path):
            os.remove(path)
    
    @staticmethod
    def measure_time(func, *args, **kwargs) -> Tuple[Any, float]:
        """Measure time."""
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        return result, end_time - start_time
    
    @staticmethod
    def create_mock_image(width: int = 100, height: int = 100, 
                         color: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
        """Create mock image."""
        return np.full((height, width, 3), color, dtype=np.uint8)
    
    @staticmethod
    def create_mock_response(status: str = "Valid", metrics: Dict = None) -> Tuple[str, Dict]:
        """Create mock response."""
        if metrics is None:
            metrics = {}
        return status, metrics


class TestDataGenerator:
    """Tests for data generator."""
    
    @staticmethod
    def generate_image_variations() -> List[Tuple[str, np.ndarray]]:
        """Generate image variations."""
        variations = []
        
        variations.append(("uniform", np.full((100, 100, 3), 200, dtype=np.uint8)))
        
        gradient = np.zeros((100, 100, 3), dtype=np.uint8)
        for i in range(100):
            value = min(200 + i, 255)
            gradient[i, :] = [value, value, value]
        variations.append(("gradient", gradient))
        
        with_objects = np.full((100, 100, 3), 240, dtype=np.uint8)
        with_objects[40:60, 40:60] = [50, 50, 50]
        variations.append(("with_objects", with_objects))
        
        noise = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        variations.append(("noise", noise))
        
        return variations
    
    @staticmethod
    def generate_config_variations() -> List[Dict[str, Any]]:
        """Generate config variations."""
        return [
            {},
            {'background_min_mean_L': 180.0},
            {
                'background_min_mean_L': 200.0,
                'background_max_var_L': 0.047,
                'contrast_delta_mu_L': 0.30,
                'glare_shadows_max_glare_pct': 0.05,
                'glare_shadows_max_shadow_pct': 0.05,
                'occlusion_valid_max': 0.02,
                'occlusion_unsure_max': 0.05
            }
        ]


class TestMockFactory:
    """Tests for mock factory."""
    
    @staticmethod
    def create_validator_mock(status: str = "Valid", metrics: Dict = None, 
                            raise_exception: bool = False):
        """Create validator mock."""
        if metrics is None:
            metrics = {}
        
        def mock_validate(image):
            if raise_exception:
                raise Exception("Mock exception")
            return status, metrics
        
        mock = Mock()
        mock.validate = mock_validate
        return mock
    
    @staticmethod
    def create_service_mock(validators: Dict[str, Mock] = None):
        """Create service mock."""
        if validators is None:
            validators = {
                'background': TestMockFactory.create_validator_mock(),
                'contrast': TestMockFactory.create_validator_mock(),
                'glare_shadows': TestMockFactory.create_validator_mock(),
                'occlusion': TestMockFactory.create_validator_mock()
            }
        
        mock_service = Mock()
        mock_service.validators = validators
        return mock_service


class TestPerformanceUtils:
    """Tests for performance utils."""
    
    @staticmethod
    def benchmark_function(func, iterations: int = 100, *args, **kwargs) -> Dict[str, float]:
        """Benchmark function."""
        times = []
        for _ in range(iterations):
            _, execution_time = TestUtils.measure_time(func, *args, **kwargs)
            times.append(execution_time)
        
        return {
            'min': min(times),
            'max': max(times),
            'avg': sum(times) / len(times),
            'total': sum(times)
        }
    
    @staticmethod
    def memory_usage_mb() -> float:
        """Report the current process memory usage in megabytes."""
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024


class TestAssertionUtils:
    """Tests for assertion utils."""
    
    @staticmethod
    def assert_status_valid(status: str, valid_statuses: List[str] = None):
        """Assert status valid."""
        if valid_statuses is None:
            valid_statuses = ["Valid", "Invalid", "Unsure"]
        assert status in valid_statuses, f"Status {status} not in {valid_statuses}"
    
    @staticmethod
    def assert_metrics_structure(metrics: Dict, required_keys: List[str] = None):
        """Assert metrics structure."""
        assert isinstance(metrics, dict), "Metrics should be a dictionary"
        if required_keys:
            for key in required_keys:
                assert key in metrics, f"Required key {key} not found in metrics"
    
    @staticmethod
    def assert_performance_within_limits(execution_time: float, max_time: float):
        """Assert performance within limits."""
        assert execution_time <= max_time, f"Execution time {execution_time}s exceeds limit {max_time}s"


class TestContextManager:
    """Tests for context manager."""
    
    def __init__(self, setup_func=None, teardown_func=None):
        self.setup_func = setup_func
        self.teardown_func = teardown_func
    
    def __enter__(self):
        if self.setup_func:
            self.setup_func()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.teardown_func:
            self.teardown_func()


class TestDataCleanup:
    """Tests for data cleanup."""
    
    def __init__(self):
        self.cleanup_items = []
    
    def add_file(self, file_path: str):
        """Add file."""
        self.cleanup_items.append(('file', file_path))
    
    def add_directory(self, dir_path: str):
        """Add directory."""
        self.cleanup_items.append(('directory', dir_path))
    
    def cleanup(self):
        """Remove tracked temporary files and directories."""
        for item_type, path in self.cleanup_items:
            if item_type == 'file' and os.path.exists(path):
                os.remove(path)
            elif item_type == 'directory' and os.path.exists(path):
                import shutil
                shutil.rmtree(path)
        self.cleanup_items.clear()


def with_cleanup(cleanup_func):
    """Run the wrapped function and clean up tracked files."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            finally:
                cleanup_func()
        return wrapper
    return decorator


def skip_if_condition(condition, reason="Condition not met"):
    """Skip the wrapped test when its condition holds."""
    def decorator(func):
        if condition:
            return pytest.mark.skip(reason=reason)(func)
        return func
    return decorator


def retry_on_failure(max_retries: int = 3, delay: float = 0.1):
    """Retry the wrapped operation after a failure."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise e
                    time.sleep(delay)
            return wrapper
        return decorator
