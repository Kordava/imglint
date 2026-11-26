"""Shared pytest fixtures, synthetic JPEG factories, and collection hooks."""
import pytest
import sys
import os
import io
import numpy as np
import cv2
from PIL import Image
from fastapi.testclient import TestClient

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# from tests.utils import TestUtils, TestAssertionUtils


def _encode_jpg(arr):
    """Encode an image as JPEG bytes."""
    ok, buf = cv2.imencode(".jpg", arr)
    assert ok
    return io.BytesIO(buf.tobytes())


@pytest.fixture(scope="session")
def running_client():
    """Run a configured application with its native detectors for the test session."""
    from main import create_app
    from src.config.config import Config

    with TestClient(create_app(Config())) as test_client:
        yield test_client


@pytest.fixture
def client(running_client, monkeypatch):
    """Give each test a fresh set of counters without reopening native detectors."""
    from src.validation_service import ValidationMetrics

    service = running_client.app.state.validation_service
    monkeypatch.setattr(service, "metrics", ValidationMetrics())
    return running_client


@pytest.fixture
def flat_bg_image_factory():
    """Create JPEGs with a uniformly lit background and optional noise."""
    def _make(mean_L=220, noise=1, size=(512, 384)):
        h, w = size[1], size[0]
        base = np.full((h, w, 3), mean_L, dtype=np.uint8)
        noise_mat = np.random.default_rng(23).normal(0, noise, (h, w, 1)).astype(np.int16)
        img = np.clip(base.astype(np.int16) + noise_mat, 0, 255).astype(np.uint8)
        return _encode_jpg(img)
    return _make


@pytest.fixture
def small_image_factory():
    """Create JPEGs at small image dimensions."""
    def _make(size=(64, 48)):
        h, w = size[1], size[0]
        img = np.full((h, w, 3), 200, dtype=np.uint8)
        return _encode_jpg(img)
    return _make


@pytest.fixture
def exif_rotated_image_factory():
    """Create a JPEG with an EXIF rotation tag."""
    def _make(orientation=6):  # Rotate 90 CW
        img = Image.new("RGB", (200, 300), (220, 220, 220))
        bio = io.BytesIO()
        exif = img.getexif()
        exif[274] = orientation
        img.save(bio, format="JPEG", exif=exif)
        bio.seek(0)
        return bio
    return _make

def pytest_configure(config):
    """Register custom pytest markers."""
    config.addinivalue_line("markers", "performance_test(timeout): mark test as a performance test with a timeout in seconds")
    
    config.addinivalue_line("markers", "unit_test: mark test as a unit test")
    config.addinivalue_line("markers", "integration_test: mark test as an integration test")
    config.addinivalue_line("markers", "api_test: mark test as an API integration test")

def pytest_collection_modifyitems(config, items):
    """Assign test markers during collection."""
    for item in items:
        if "unit/" in str(item.fspath):
            item.add_marker(pytest.mark.unit_test)
        elif "integration/" in str(item.fspath):
            item.add_marker(pytest.mark.integration_test)
        
        if "test_api_integration" in str(item.fspath):
            item.add_marker(pytest.mark.api_test)
