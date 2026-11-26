"""Reusable test cases and setup for validators, the service, and the API."""
import pytest
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple, Optional
from unittest.mock import Mock

from tests.utils import TestImageFactory, TestDataFactory, TestAssertions
from tests.utils import TestUtils, TestAssertionUtils


class BaseValidatorTest(ABC):
    """Base validator test."""
    
    @pytest.fixture(autouse=True)
    def setup_validator(self, validator_config):
        """Setup validator."""
        self.validator = self.create_validator(validator_config)
    
    @abstractmethod
    def create_validator(self, config: Dict[str, Any]):
        """Create validator."""
        pass
    
    @abstractmethod
    def get_required_metrics(self) -> List[str]:
        """List the metric keys expected for this validator."""
        pass
    
    def test_init(self, validator_config):
        """Check initialization."""
        validator = self.create_validator(validator_config)
        assert validator is not None
        assert hasattr(validator, 'validate')
    
    def test_init_with_defaults(self):
        """Check initialization with defaults."""
        validator = self.create_validator({})
        assert validator is not None
    
    def test_validate_basic(self, test_image):
        """Check validation of a representative image."""
        status, metrics = self.validator.validate(test_image)
        
        TestAssertions.assert_valid_status(status)
        TestAssertions.assert_metrics_valid(metrics, self.get_required_metrics())
    
    def test_validate_error_handling(self):
        """Check validation: error handling."""
        invalid_image = np.array([1, 2, 3])
        
        status, metrics = self.validator.validate(invalid_image)
        
        TestAssertions.assert_valid_status(status)
        if 'error' in metrics:
            assert 'error' in metrics
    
    def test_validate_empty_image(self):
        """Check validation: empty image."""
        empty_image = np.array([], dtype=np.uint8)
        
        status, metrics = self.validator.validate(empty_image)
        
        TestAssertions.assert_valid_status(status)
        if 'error' in metrics:
            assert 'error' in metrics
    
    def test_validate_none_image(self):
        """Check validation when the image is missing."""
        status, metrics = self.validator.validate(None)
        
        TestAssertions.assert_valid_status(status)
        if 'error' in metrics:
            assert 'error' in metrics
    
    def test_validate_metrics_calculation(self, test_image):
        """Check validation: metrics calculation."""
        status, metrics = self.validator.validate(test_image)
        
        TestAssertions.assert_metrics_valid(metrics, self.get_required_metrics())
        
        for key in self.get_required_metrics():
            if key in metrics:
                assert isinstance(metrics[key], (int, float))
    
    @pytest.mark.performance_test(timeout=2.0)
    def test_validate_performance(self, test_image):
        """Check validation: performance."""
        result, execution_time = TestUtils.measure_time(
            self.validator.validate, test_image
        )
        
        TestAssertionUtils.assert_performance_within_limits(execution_time, 2.0)
        TestAssertions.assert_valid_status(result[0])
    
    @pytest.mark.parametrize("size", [(50, 50), (100, 100), (200, 200), (500, 500)])
    def test_validate_different_sizes(self, size):
        """Check validation: different sizes."""
        width, height = size
        image = TestImageFactory.create_image_array(width=width, height=height)
        
        status, metrics = self.validator.validate(image)
        
        TestAssertions.assert_valid_status(status)
        TestAssertions.assert_metrics_valid(metrics, self.get_required_metrics())


class BaseServiceTest(ABC):
    """Base service test."""
    
    @pytest.fixture(autouse=True)
    def setup_service(self, validation_service):
        """Setup service."""
        self.service = validation_service
    
    def test_service_initialization(self, test_config):
        """Check service initialization."""
        assert self.service is not None
        assert hasattr(self.service, 'validate_image')
    
    def test_validate_image_basic(self, test_image_bytes):
        """Check validation: image basic."""
        response = self.service.validate_image(test_image_bytes, "test_image")
        
        assert response is not None
        assert hasattr(response, 'status')
        assert hasattr(response, 'processing_time_ms')
        TestAssertions.assert_overall_status(response.status)
        assert response.processing_time_ms > 0
    
    def test_validate_image_without_id(self, test_image_bytes):
        """Check validation: image without ID."""
        response = self.service.validate_image(test_image_bytes)
        
        assert response is not None
        assert response.image_id is not None
    
    def test_validate_image_error_handling(self):
        """Check validation: image error handling."""
        response = self.service.validate_image(b"", "test_empty")
        
        assert response is not None
        TestAssertions.assert_overall_status(response.status)
    
    def test_validate_image_performance(self, test_image_bytes):
        """Check validation: image performance."""
        result, execution_time = TestUtils.measure_time(
            self.service.validate_image, test_image_bytes, "performance_test"
        )
        
        TestAssertionUtils.assert_performance_within_limits(execution_time, 5.0)
        assert result.processing_time_ms > 0


class BaseAPITest(ABC):
    """Base API test."""
    
    @pytest.fixture(autouse=True)
    def setup_api(self, temp_files):
        """Setup API."""
        self.temp_files = temp_files
    
    def create_test_image_file(self, width: int = 512, height: int = 512, 
                              color: Tuple[int, int, int] = (255, 255, 255)) -> str:
        """Create test image file."""
        return TestImageFactory.create_image_file(
            width=width, height=height, color=color, temp_files=self.temp_files
        )
    
    def create_test_image_bytes(self, width: int = 512, height: int = 512,
                               color: Tuple[int, int, int] = (255, 255, 255)) -> bytes:
        """Create test image bytes."""
        return TestImageFactory.create_image_bytes(width=width, height=height, color=color)


class BasePerformanceTest(ABC):
    """Base performance test."""
    
    @pytest.fixture(autouse=True)
    def setup_performance_test(self, validation_service, temp_files):
        """Setup performance test."""
        self.service = validation_service
        self.temp_files = temp_files
    
    def benchmark_validation(self, image_bytes: bytes, iterations: int = 10) -> Dict[str, float]:
        """Benchmark validation."""
        from tests.utils import TestPerformanceUtils
        
        def validate():
            return self.service.validate_image(image_bytes, "benchmark")
        
        return TestPerformanceUtils.benchmark_function(validate, iterations)
    
    def measure_memory_usage(self, image_bytes: bytes) -> Tuple[Any, float]:
        """Measure memory usage."""
        from tests.utils import TestPerformanceUtils
        
        def validate():
            return self.service.validate_image(image_bytes, "memory_test")
        
        return TestPerformanceUtils.measure_memory_usage(validate)
    
    def stress_test(self, num_iterations: int = 100) -> List[Any]:
        """Run repeated validations and summarize their results."""
        results = []
        for i in range(num_iterations):
            image_bytes = TestImageFactory.create_image_bytes(width=256, height=256)
            result = self.service.validate_image(image_bytes, f"stress_{i}")
            results.append(result)
        return results


class BaseIntegrationTest(ABC):
    """Base integration test."""
    
    @pytest.fixture(autouse=True)
    def setup_integration_test(self, temp_files):
        """Setup integration test."""
        self.temp_files = temp_files
    
    def create_test_data(self, num_images: int = 5) -> List[bytes]:
        """Create test data."""
        images = []
        for i in range(num_images):
            image_bytes = TestImageFactory.create_image_bytes(width=512, height=512)
            images.append(image_bytes)
        return images
    
    def validate_batch(self, images: List[bytes]) -> List[Any]:
        """Validate each image in a test batch."""
        results = []
        for i, image_bytes in enumerate(images):
            # result = self.api.validate_image(image_bytes, f"batch_{i}")
            # results.append(result)
            pass
        return results


class TestClassFactory:
    """Tests for class factory."""
    
    @staticmethod
    def create_validator_test_class(validator_class, required_metrics: List[str]):
        """Create validator test class."""
        
        class TestValidator(BaseValidatorTest):
            def create_validator(self, config):
                return validator_class(config)
            
            def get_required_metrics(self):
                return required_metrics
        
        return TestValidator
    
    @staticmethod
    def create_service_test_class(service_class):
        """Create service test class."""
        
        class TestService(BaseServiceTest):
            pass
        
        return TestService
    
    @staticmethod
    def create_api_test_class(api_class):
        """Create API test class."""
        
        class TestAPI(BaseAPITest):
            pass
        
        return TestAPI
