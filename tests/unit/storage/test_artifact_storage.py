"""Check artifact writing, cleanup, and storage statistics."""
import pytest
import os
import tempfile
import shutil
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

from src.storage.artifact_storage import ArtifactStorage
from tests.utils import TestImageFactory


class TestArtifactStorage:
    """Tests for artifact storage."""
    
    @pytest.fixture
    def temp_storage_path(self):
        """Provide the temp storage path used by the tests."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def storage(self, temp_storage_path):
        """Provide the storage used by the tests."""
        return ArtifactStorage(storage_path=temp_storage_path, ttl_days=30)
    
    @pytest.fixture
    def test_image(self):
        """Check image."""
        return TestImageFactory.create_image_array(256, 256, (200, 200, 200))
    
    @pytest.fixture
    def test_mask(self):
        """Check mask."""
        return np.ones((256, 256), dtype=np.uint8) * 255
    
    def test_init(self, temp_storage_path):
        """Check initialization."""
        storage = ArtifactStorage(storage_path=temp_storage_path, ttl_days=30)
        
        assert storage is not None
        assert storage.storage_path == temp_storage_path
        assert storage.ttl_days == 30
        assert os.path.exists(temp_storage_path)
    
    def test_ensure_storage_directory(self, temp_storage_path):
        """Check ensure storage directory."""
        storage = ArtifactStorage(storage_path=temp_storage_path)
        
        assert os.path.exists(os.path.join(temp_storage_path, "masks"))
        assert os.path.exists(os.path.join(temp_storage_path, "heatmaps"))
        assert os.path.exists(os.path.join(temp_storage_path, "reports"))
    
    def test_save_background_mask(self, storage, test_image, test_mask):
        """Check saving background mask."""
        url = storage.save_background_mask(test_image, test_mask, "test_001")
        
        assert url is not None
        assert url.startswith("file://")
        assert "bg_mask_test_001" in url
        assert ".png" in url
        
        filepath = url.replace("file://", "")
        assert os.path.exists(filepath)
    
    def test_save_clothes_mask(self, storage, test_image, test_mask):
        """Check saving clothes mask."""
        url = storage.save_clothes_mask(test_image, test_mask, "test_002")
        
        assert url is not None
        assert "clothes_mask_test_002" in url
        
        filepath = url.replace("file://", "")
        assert os.path.exists(filepath)
    
    def test_save_occlusion_mask(self, storage, test_image, test_mask):
        """Check saving occlusion mask."""
        url = storage.save_occlusion_mask(test_image, test_mask, "test_003")
        
        assert url is not None
        assert "occlusion_mask_test_003" in url
        
        filepath = url.replace("file://", "")
        assert os.path.exists(filepath)
    
    def test_save_glare_heatmap(self, storage, test_image, test_mask):
        """Check saving glare heatmap."""
        url = storage.save_glare_heatmap(test_image, test_mask, "test_004")
        
        assert url is not None
        assert "glare_heatmap_test_004" in url
        
        filepath = url.replace("file://", "")
        assert os.path.exists(filepath)
    
    def test_save_shadow_heatmap(self, storage, test_image, test_mask):
        """Check saving shadow heatmap."""
        url = storage.save_shadow_heatmap(test_image, test_mask, "test_005")
        
        assert url is not None
        assert "shadow_heatmap_test_005" in url
        
        filepath = url.replace("file://", "")
        assert os.path.exists(filepath)
    
    def test_save_pose_landmarks(self, storage, test_image):
        """Check saving an image annotated with pose landmarks."""
        url = storage.save_pose_landmarks(test_image, test_image, "test_006")
        
        assert url is not None
        assert "pose_landmarks_test_006" in url
        
        filepath = url.replace("file://", "")
        assert os.path.exists(filepath)
    
    def test_save_hands_landmarks(self, storage, test_image):
        """Check saving an image annotated with hand landmarks."""
        url = storage.save_hands_landmarks(test_image, test_image, "test_007")
        
        assert url is not None
        assert "hands_landmarks_test_007" in url
        
        filepath = url.replace("file://", "")
        assert os.path.exists(filepath)
    
    def test_save_validation_report(self, storage):
        """Check saving validation report."""
        validation_result = {
            "status": "ACCEPT",
            "background": {"status": "Valid", "mean_L": 235.0},
            "processing_time_ms": 250.0
        }
        
        url = storage.save_validation_report(validation_result, "test_008")
        
        assert url is not None
        assert "validation_report_test_008" in url
        assert ".json" in url
        
        filepath = url.replace("file://", "")
        assert os.path.exists(filepath)
        
        import json
        with open(filepath, 'r') as f:
            report = json.load(f)
        
        assert report['image_id'] == "test_008"
        assert 'timestamp' in report
        assert 'validation_result' in report
        assert report['validation_result']['status'] == "ACCEPT"
    
    def test_save_error_handling(self, storage):
        """Check error handling when saving an artifact fails."""
        invalid_mask = None
        
        url = storage.save_background_mask(None, invalid_mask, "test_error")
        
        assert url is None
    
    def test_get_storage_stats_empty(self, storage):
        """Check retrieval of storage stats empty."""
        stats = storage.get_storage_stats()
        
        assert stats['total_files'] == 0
        assert stats['total_size_bytes'] == 0
        assert stats['total_size_mb'] == 0.0
        assert stats['storage_path'] == storage.storage_path
        assert stats['ttl_days'] == 30
    
    def test_get_storage_stats(self, storage, test_image, test_mask):
        """Check retrieval of storage stats."""
        storage.save_background_mask(test_image, test_mask, "test_stat_1")
        storage.save_clothes_mask(test_image, test_mask, "test_stat_2")
        storage.save_occlusion_mask(test_image, test_mask, "test_stat_3")
        
        stats = storage.get_storage_stats()
        
        assert stats['total_files'] == 3
        assert stats['total_size_bytes'] > 0
        assert stats['total_size_mb'] > 0
    
    def test_cleanup_expired_artifacts(self, storage, test_image, test_mask):
        """Check cleanup expired artifacts."""
        url = storage.save_background_mask(test_image, test_mask, "test_cleanup")
        filepath = url.replace("file://", "")
        
        old_time = (datetime.now() - timedelta(days=35)).timestamp()
        os.utime(filepath, (old_time, old_time))
        
        storage.cleanup_expired_artifacts()
        
        assert not os.path.exists(filepath)
    
    def test_cleanup_keeps_fresh_artifacts(self, storage, test_image, test_mask):
        """Check cleanup keeps fresh artifacts."""
        url = storage.save_background_mask(test_image, test_mask, "test_fresh")
        filepath = url.replace("file://", "")
        
        storage.cleanup_expired_artifacts()
        
        assert os.path.exists(filepath)
    
    def test_multiple_saves_same_id(self, storage, test_image, test_mask):
        """Check multiple saves same ID."""
        url1 = storage.save_background_mask(test_image, test_mask, "test_multi")
        url2 = storage.save_background_mask(test_image, test_mask, "test_multi")
        
        assert url1 != url2
        
        assert os.path.exists(url1.replace("file://", ""))
        assert os.path.exists(url2.replace("file://", ""))
    
    def test_save_large_mask(self, storage, test_image):
        """Check saving large mask."""
        large_mask = np.ones((2048, 2048), dtype=np.uint8) * 255
        
        url = storage.save_background_mask(test_image, large_mask, "test_large")
        
        assert url is not None
        filepath = url.replace("file://", "")
        assert os.path.exists(filepath)
        
        file_size = os.path.getsize(filepath)
        assert file_size > 0
    
    def test_concurrent_saves(self, storage, test_image, test_mask):
        """Check concurrent saves."""
        import threading
        
        urls = []
        
        def save_artifact():
            url = storage.save_background_mask(test_image, test_mask, "test_concurrent")
            urls.append(url)
        
        threads = []
        for _ in range(5):
            thread = threading.Thread(target=save_artifact)
            threads.append(thread)
            thread.start()
        
        for thread in threads:
            thread.join()
        
        assert len(urls) == 5
        assert len(set(urls)) == 5
        
        for url in urls:
            filepath = url.replace("file://", "")
            assert os.path.exists(filepath)


class TestArtifactStorageEdgeCases:
    """Tests for artifact storage edge cases."""
    
    def test_invalid_storage_path(self):
        """Check invalid storage path."""
        storage = ArtifactStorage(storage_path="/tmp/test_invalid_storage_12345")
        
        assert os.path.exists("/tmp/test_invalid_storage_12345")
        
        if os.path.exists("/tmp/test_invalid_storage_12345"):
            shutil.rmtree("/tmp/test_invalid_storage_12345")
    
    def test_zero_ttl(self):
        """Check zero TTL."""
        storage = ArtifactStorage(ttl_days=0)
        assert storage.ttl_days == 0
    
    def test_negative_ttl(self):
        """Check negative TTL."""
        storage = ArtifactStorage(ttl_days=-1)
        assert storage.ttl_days == -1
    
    def test_empty_validation_result(self):
        """Check empty validation result."""
        storage = ArtifactStorage()
        url = storage.save_validation_report({}, "test_empty")
        
        assert url is not None
        
        if os.path.exists(storage.storage_path):
            shutil.rmtree(storage.storage_path)


if __name__ == "__main__":
    pytest.main([__file__, '-v'])



