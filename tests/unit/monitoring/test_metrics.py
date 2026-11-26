"""Check metric collection, caching, and summary calculations."""
import pytest
import time
from datetime import datetime

from src.monitoring.metrics import MetricsCollector


class TestMetricsCollector:
    """Tests for metrics collector."""
    
    @pytest.fixture
    def collector(self):
        """Provide the collector used by the tests."""
        return MetricsCollector(max_history_size=100)
    
    def test_init(self):
        """Check initialization."""
        collector = MetricsCollector(max_history_size=100)
        assert collector is not None
        assert collector.max_history_size == 100
        assert len(collector.processing_times) == 0
        assert len(collector.status_counts) == 0
    
    def test_record_processing_time(self, collector):
        """Check record processing time."""
        collector.record_processing_time(250.5)
        collector.record_processing_time(300.0)
        collector.record_processing_time(150.0)
        
        assert len(collector.processing_times) == 3
        assert 250.5 in collector.processing_times
    
    def test_record_processing_time_with_rule(self, collector):
        """Check record processing time with rule."""
        collector.record_processing_time(100.0, rule_name="background")
        collector.record_processing_time(150.0, rule_name="background")
        collector.record_processing_time(200.0, rule_name="contrast")
        
        assert len(collector.rule_processing_times["background"]) == 2
        assert len(collector.rule_processing_times["contrast"]) == 1
    
    def test_record_status(self, collector):
        """Check record status."""
        collector.record_status("ACCEPT")
        collector.record_status("ACCEPT")
        collector.record_status("REJECT")
        collector.record_status("NEEDS_REVIEW")
        
        assert collector.status_counts["ACCEPT"] == 2
        assert collector.status_counts["REJECT"] == 1
        assert collector.status_counts["NEEDS_REVIEW"] == 1
    
    def test_record_status_with_rule(self, collector):
        """Check record status with rule."""
        collector.record_status("Valid", rule_name="background")
        collector.record_status("Invalid", rule_name="background")
        collector.record_status("Valid", rule_name="contrast")
        
        assert collector.rule_status_counts["background"]["Valid"] == 1
        assert collector.rule_status_counts["background"]["Invalid"] == 1
        assert collector.rule_status_counts["contrast"]["Valid"] == 1
    
    def test_record_error(self, collector):
        """Check record error."""
        collector.record_error("validation_error")
        collector.record_error("timeout_error")
        collector.record_error("validation_error")
        
        assert collector.error_counts["validation_error"] == 2
        assert collector.error_counts["timeout_error"] == 1
    
    def test_record_error_with_rule(self, collector):
        """Check record error with rule."""
        collector.record_error("processing_error", rule_name="background")
        
        assert collector.error_counts["background_processing_error"] == 1
    
    def test_record_request(self, collector):
        """Check record request."""
        collector.record_request("validate")
        collector.record_request("validate")
        collector.record_request("validate_batch", batch_size=5)
        
        assert collector.request_counts["validate"] == 2
        assert collector.request_counts["validate_batch"] == 1
        assert 5 in collector.batch_sizes
    
    def test_get_performance_metrics_empty(self, collector):
        """Check retrieval of performance metrics empty."""
        metrics = collector.get_performance_metrics()
        
        assert metrics['avg_processing_time_ms'] == 0.0
        assert metrics['p50_processing_time_ms'] == 0.0
        assert metrics['p95_processing_time_ms'] == 0.0
    
    def test_get_performance_metrics(self, collector):
        """Check retrieval of performance metrics."""
        times = [100, 200, 300, 400, 500]
        for t in times:
            collector.record_processing_time(t)
        
        metrics = collector.get_performance_metrics()
        
        assert metrics['avg_processing_time_ms'] == 300.0
        assert metrics['p50_processing_time_ms'] == 300
        assert metrics['min_processing_time_ms'] == 100
        assert metrics['max_processing_time_ms'] == 500
        assert metrics['total_requests'] == 5
    
    def test_get_performance_metrics_p95(self, collector):
        """Check retrieval of performance metrics p95."""
        for i in range(100):
            collector.record_processing_time(i * 10)
        
        metrics = collector.get_performance_metrics()
        
        assert 900 <= metrics['p95_processing_time_ms'] <= 1000
    
    def test_get_rule_performance_metrics(self, collector):
        """Check retrieval of rule performance metrics."""
        collector.record_processing_time(100, "background")
        collector.record_processing_time(200, "background")
        collector.record_processing_time(300, "contrast")
        
        metrics = collector.get_rule_performance_metrics()
        
        assert "background" in metrics
        assert "contrast" in metrics
        assert metrics["background"]["avg_time_ms"] == 150.0
        assert metrics["background"]["count"] == 2
        assert metrics["contrast"]["avg_time_ms"] == 300.0
    
    def test_get_status_distribution(self, collector):
        """Check retrieval of status distribution."""
        collector.record_status("ACCEPT")
        collector.record_status("ACCEPT")
        collector.record_status("ACCEPT")
        collector.record_status("REJECT")
        
        distribution = collector.get_status_distribution()
        
        assert distribution['total_requests'] == 4
        assert distribution['status_distribution']['ACCEPT'] == 75.0  # 3/4
        assert distribution['status_distribution']['REJECT'] == 25.0  # 1/4
    
    def test_get_rule_status_distribution(self, collector):
        """Check retrieval of rule status distribution."""
        collector.record_status("Valid", rule_name="background")
        collector.record_status("Valid", rule_name="background")
        collector.record_status("Invalid", rule_name="background")
        
        distribution = collector.get_rule_status_distribution()
        
        assert "background" in distribution
        assert distribution["background"]["total_validations"] == 3
        assert distribution["background"]["status_distribution"]["Valid"] == pytest.approx(66.67, rel=0.1)
        assert distribution["background"]["status_distribution"]["Invalid"] == pytest.approx(33.33, rel=0.1)
    
    def test_get_error_metrics(self, collector):
        """Check retrieval of error metrics."""
        collector.record_error("validation_error")
        collector.record_error("timeout_error")
        collector.record_status("ACCEPT")
        collector.record_status("REJECT")
        
        metrics = collector.get_error_metrics()
        
        assert metrics['total_errors'] == 2
        assert metrics['error_rate'] == 100.0
        assert "validation_error" in metrics['error_counts']
    
    def test_get_throughput_metrics(self, collector):
        """Check retrieval of throughput metrics."""
        collector.record_request("validate")
        collector.record_request("validate")
        collector.record_request("validate_batch", batch_size=5)
        
        time.sleep(0.1)
        
        metrics = collector.get_throughput_metrics()
        
        assert metrics['total_requests'] == 3
        assert metrics['uptime_seconds'] > 0
        assert metrics['requests_per_second'] > 0
        assert metrics['avg_batch_size'] == 5.0
    
    def test_get_health_metrics_unknown(self, collector):
        """Check retrieval of health metrics unknown."""
        health = collector.get_health_metrics()
        
        assert health['health_status'] == 'unknown'
        assert health['recent_avg_time_ms'] == 0.0
        assert health['error_rate'] == 0.0
    
    def test_get_health_metrics_healthy(self, collector):
        """Check retrieval of health metrics healthy."""
        for _ in range(10):
            collector.record_processing_time(250)
            collector.record_status("ACCEPT")
        
        health = collector.get_health_metrics()
        
        assert health['health_status'] == 'healthy'
        assert health['recent_avg_time_ms'] == 250.0
        assert health['error_rate'] == 0.0
    
    def test_get_health_metrics_degraded_slow(self, collector):
        """Check retrieval of health metrics degraded slow."""
        for _ in range(10):
            collector.record_processing_time(1500)  # > 1000ms
            collector.record_status("ACCEPT")
        
        health = collector.get_health_metrics()
        
        assert health['health_status'] == 'degraded'
        assert health['recent_avg_time_ms'] > 1000
    
    def test_get_health_metrics_degraded_errors(self, collector):
        """Check retrieval of health metrics degraded errors."""
        for _ in range(10):
            collector.record_processing_time(100.0)
        
        for _ in range(6):
            collector.record_error("validation_error")
            collector.record_status("REJECT")
        for _ in range(34):
            collector.record_status("ACCEPT")
        
        health = collector.get_health_metrics()
        
        assert health['health_status'] == 'degraded'
        assert health['error_rate'] > 10
    
    def test_get_health_metrics_warning(self, collector):
        """Check retrieval of health metrics warning."""
        for _ in range(10):
            collector.record_processing_time(100.0)
        
        for _ in range(3):
            collector.record_error("validation_error")
            collector.record_status("REJECT")
        for _ in range(37):
            collector.record_status("ACCEPT")
        
        health = collector.get_health_metrics()
        
        assert health['health_status'] == 'warning'
        assert 5 < health['error_rate'] <= 10
    
    def test_reset_metrics(self, collector):
        """Check reset metrics."""
        collector.record_processing_time(250)
        collector.record_status("ACCEPT")
        collector.record_error("test_error")
        collector.record_request("validate")
        
        collector.reset_metrics()
        
        assert len(collector.processing_times) == 0
        assert len(collector.status_counts) == 0
        assert len(collector.error_counts) == 0
        assert len(collector.request_counts) == 0
    
    def test_get_all_metrics(self, collector):
        """Check retrieval of all metrics."""
        collector.record_processing_time(250)
        collector.record_status("ACCEPT")
        collector.record_error("test_error")
        collector.record_request("validate")
        
        all_metrics = collector.get_all_metrics()
        
        assert 'performance' in all_metrics
        assert 'rule_performance' in all_metrics
        assert 'status_distribution' in all_metrics
        assert 'rule_status_distribution' in all_metrics
        assert 'errors' in all_metrics
        assert 'throughput' in all_metrics
        assert 'health' in all_metrics
        assert 'timestamp' in all_metrics
    
    def test_thread_safety(self, collector):
        """Check thread safety."""
        import threading
        
        def record_data():
            for _ in range(20):
                collector.record_processing_time(250)
                collector.record_status("ACCEPT")
        
        threads = []
        for _ in range(3):
            thread = threading.Thread(target=record_data)
            threads.append(thread)
            thread.start()
        
        for thread in threads:
            thread.join()
        
        assert len(collector.processing_times) == 60
        assert collector.status_counts["ACCEPT"] == 60
    
    def test_max_history_size_limit(self, collector):
        """Check max history size limit."""
        for i in range(120):
            collector.record_processing_time(i)
        
        assert len(collector.processing_times) == 100
        assert 119 in collector.processing_times
        assert 0 not in collector.processing_times


class TestMetricsCollectorEdgeCases:
    """Tests for metrics collector edge cases."""
    
    def test_empty_metrics(self):
        """Check empty metrics."""
        collector = MetricsCollector()
        
        metrics = collector.get_all_metrics()
        
        assert metrics is not None
        assert metrics['performance']['avg_processing_time_ms'] == 0.0
        assert metrics['status_distribution']['total_requests'] == 0
    
    def test_single_data_point(self):
        """Check single data point."""
        collector = MetricsCollector()
        collector.record_processing_time(250)
        
        metrics = collector.get_performance_metrics()
        
        assert metrics['avg_processing_time_ms'] == 250
        assert metrics['p50_processing_time_ms'] == 250
        assert metrics['p95_processing_time_ms'] == 250
    
    def test_zero_processing_time(self):
        """Check zero processing time."""
        collector = MetricsCollector()
        collector.record_processing_time(0.0)
        
        metrics = collector.get_performance_metrics()
        
        assert metrics['min_processing_time_ms'] == 0.0
    
    def test_very_large_processing_time(self):
        """Check very large processing time."""
        collector = MetricsCollector()
        collector.record_processing_time(999999.9)
        
        metrics = collector.get_performance_metrics()
        
        assert metrics['max_processing_time_ms'] == 999999.9


if __name__ == "__main__":
    pytest.main([__file__, '-v'])


