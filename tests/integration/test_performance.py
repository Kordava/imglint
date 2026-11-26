"""Exercise validation latency, throughput, and concurrent requests."""
from concurrent.futures import ThreadPoolExecutor
from math import isfinite

import pytest
import time
import numpy as np
from PIL import Image
import io
import tempfile
import os
from unittest.mock import Mock

from src.config.config import Config
from src.validation_service import ValidationService
from tests.integration.conftest import TestImageFactory, TestAssertions
from tests.utils import TestUtils, TestAssertionUtils


class TestPerformance:
    """Tests for performance."""
    
    @pytest.fixture(autouse=True)
    def setup_performance_test(self, validation_service, temp_files):
        """Setup performance test."""
        self.service = validation_service
        self.temp_files = temp_files
    
    def test_validation_performance_small_image(self):
        """Check validation performance small image."""
        image_bytes = TestImageFactory.create_image_bytes(width=100, height=100)
        
        start_time = time.time()
        response = self.service.validate_image(image_bytes, "test_small")
        end_time = time.time()
        
        total_time = end_time - start_time
        processing_time = response.processing_time_ms / 1000.0
        
        assert total_time < 3.0
        assert processing_time < 3.0
        assert response.processing_time_ms > 0
    
    def test_validation_performance_medium_image(self):
        """Check validation performance medium image."""
        image_bytes = TestImageFactory.create_image_bytes(width=512, height=512)
        
        start_time = time.time()
        response = self.service.validate_image(image_bytes, "test_medium")
        end_time = time.time()
        
        total_time = end_time - start_time
        processing_time = response.processing_time_ms / 1000.0
        
        assert total_time < 3.0
        assert processing_time < 3.0
        assert response.processing_time_ms > 0
    
    def test_validation_performance_large_image(self):
        """Check validation performance large image."""
        image_bytes = TestImageFactory.create_image_bytes(width=1024, height=1024)
        
        start_time = time.time()
        response = self.service.validate_image(image_bytes, "test_large")
        end_time = time.time()
        
        total_time = end_time - start_time
        processing_time = response.processing_time_ms / 1000.0
        
        assert total_time < 3.0
        assert processing_time < 3.0
        assert response.processing_time_ms > 0
    
    def test_validation_performance_very_large_image(self):
        """Check validation performance very large image."""
        image_bytes = TestImageFactory.create_image_bytes(width=2000, height=2000)
        
        start_time = time.time()
        response = self.service.validate_image(image_bytes, "test_very_large")
        end_time = time.time()
        
        total_time = end_time - start_time
        processing_time = response.processing_time_ms / 1000.0
        
        assert total_time < 3.0
        assert processing_time < 3.0
        assert response.processing_time_ms > 0
    
    @pytest.mark.parametrize("num_images", [1, 5, 10, 20])
    def test_validation_performance_multiple_images(self, num_images):
        """Check validation performance multiple images."""
        images = []
        for i in range(num_images):
            image_bytes = TestImageFactory.create_image_bytes(width=512, height=512)
            images.append(image_bytes)
        
        start_time = time.time()
        responses = []
        for i, image_bytes in enumerate(images):
            response = self.service.validate_image(image_bytes, f"test_multiple_{i}")
            responses.append(response)
        end_time = time.time()
        
        total_time = end_time - start_time
        avg_processing_time = sum(r.processing_time_ms for r in responses) / len(responses)
        
        max_total_time = num_images * 2.0
        max_avg_time = 5.0
        
        TestAssertionUtils.assert_performance_within_limits(total_time, max_total_time)
        TestAssertionUtils.assert_performance_within_limits(avg_processing_time / 1000, max_avg_time)
        assert all(r.processing_time_ms > 0 for r in responses)
    
    def test_validation_performance_different_sizes(self):
        """Check validation performance different sizes."""
        sizes = [(100, 100), (256, 256), (512, 512), (1024, 1024), (2048, 2048)]
        
        for width, height in sizes:
            image_bytes = TestImageFactory.create_image_bytes(width=width, height=height)
            
            start_time = time.time()
            response = self.service.validate_image(image_bytes, f"test_{width}x{height}")
            end_time = time.time()
            
            total_time = end_time - start_time
            processing_time = response.processing_time_ms / 1000.0
            
            assert total_time < 3.0
            assert processing_time < 3.0
            assert response.processing_time_ms > 0
    
    def test_validation_performance_with_objects(self):
        """Check validation performance with objects."""
        image = Image.new('RGB', (512, 512), (240, 240, 240))
        for i in range(200, 312):
            for j in range(200, 312):
                image.putpixel((i, j), (50, 50, 50))
        
        img_bytes = io.BytesIO()
        image.save(img_bytes, format='JPEG')
        image_bytes = img_bytes.getvalue()
        
        start_time = time.time()
        response = self.service.validate_image(image_bytes, "test_with_objects")
        end_time = time.time()
        
        total_time = end_time - start_time
        processing_time = response.processing_time_ms / 1000.0
        
        assert total_time < 3.0
        assert processing_time < 3.0
        assert response.processing_time_ms > 0
    
    def test_validation_performance_with_noise(self):
        """Check validation performance with noise."""
        image = np.random.randint(200, 255, (512, 512, 3), dtype=np.uint8)
        image = Image.fromarray(image)
        
        img_bytes = io.BytesIO()
        image.save(img_bytes, format='JPEG')
        image_bytes = img_bytes.getvalue()
        
        start_time = time.time()
        response = self.service.validate_image(image_bytes, "test_with_noise")
        end_time = time.time()
        
        total_time = end_time - start_time
        processing_time = response.processing_time_ms / 1000.0
        
        assert total_time < 3.0
        assert processing_time < 3.0
        assert response.processing_time_ms > 0
    
    def test_validation_performance_memory_usage(self, monkeypatch):
        from src.image_context import ImageContext

        closed = []
        original_close = ImageContext.close

        def track_close(context):
            had_helper = context._segmentation_helper is not None
            original_close(context)
            assert context._segmentation_helper is None
            closed.append(had_helper)

        monkeypatch.setattr(ImageContext, "close", track_close)
        image = TestImageFactory.create_image_bytes(width=1024, height=1024)
        for index in range(3):
            assert self.service.validate_image(image, f"test_memory_{index}").image_id == f"test_memory_{index}"
        assert closed == [True, True, True]

    def test_validation_performance_cpu_usage(self):
        image = TestImageFactory.create_image_bytes(width=1024, height=1024)
        start = time.perf_counter()
        response = self.service.validate_image(image, "test_cpu")
        elapsed_ms = (time.perf_counter() - start) * 1000

        assert response.image_id == "test_cpu"
        assert isfinite(response.processing_time_ms) and response.processing_time_ms > 0
        assert response.processing_time_ms <= elapsed_ms + 1

    def test_validation_performance_concurrent(self):
        image = TestImageFactory.create_image_bytes(width=512, height=512)
        ids = [f"test_concurrent_{index}" for index in range(3)]

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(self.service.validate_image, image, image_id) for image_id in ids]
            responses = [future.result(timeout=20) for future in futures]

        assert [response.image_id for response in responses] == ids
        for response in responses:
            assert isfinite(response.processing_time_ms) and response.processing_time_ms > 0
            assert response.status in {"Valid", "Invalid", "Unsure"}

    def test_validation_performance_scalability(self):
        """Check validation performance scalability."""
        sizes = [100, 200, 400, 800, 1600]
        processing_times = []
        
        for size in sizes:
            image_bytes = TestImageFactory.create_image_bytes(width=size, height=size)
            
            start_time = time.time()
            response = self.service.validate_image(image_bytes, f"test_scalability_{size}")
            end_time = time.time()
            
            processing_time = response.processing_time_ms
            processing_times.append(processing_time)
            
            assert processing_time < 2000
        
        if len(processing_times) > 1:
            for i in range(1, len(processing_times)):
                ratio = processing_times[i] / processing_times[i-1]
                assert ratio < 5.0
    
    def test_validation_performance_consistency(self):
        """Check validation performance consistency."""
        image_bytes = TestImageFactory.create_image_bytes(width=512, height=512)
        processing_times = []
        
        for i in range(5):
            start_time = time.time()
            response = self.service.validate_image(image_bytes, f"test_consistency_{i}")
            end_time = time.time()
            
            processing_time = response.processing_time_ms
            processing_times.append(processing_time)
            
            assert processing_time < 2000
        
        avg_time = sum(processing_times) / len(processing_times)
        max_time = max(processing_times)
        min_time = min(processing_times)
        
        assert max_time / min_time < 5.0
        assert avg_time < 2000
