"""Collect request timings, verdicts, and errors, then summarize them for monitoring."""

import time
import threading
from typing import Dict, Any, List
from collections import defaultdict, deque
from datetime import datetime, timedelta


class MetricsCollector:
    """Rolling validation metrics and cached summaries."""
    
    def __init__(self, max_history_size: int = 1000):
        self.max_history_size = max_history_size
        self.lock = threading.Lock()
        
        self.processing_times = deque(maxlen=max_history_size)
        self.rule_processing_times = defaultdict(lambda: deque(maxlen=max_history_size))
        
        self.status_counts = defaultdict(int)
        self.rule_status_counts = defaultdict(lambda: defaultdict(int))
        
        self.error_counts = defaultdict(int)
        
        self.request_counts = defaultdict(int)
        self.batch_sizes = deque(maxlen=max_history_size)
        
        self.start_time = time.time()
        self.last_reset = time.time()
        
        self._cache = {}
        self._cache_ttl = 5.0
    
    def record_processing_time(self, processing_time_ms: float, rule_name: str = None):
        """Record processing time in milliseconds."""
        with self.lock:
            self.processing_times.append(processing_time_ms)
            if rule_name:
                self.rule_processing_times[rule_name].append(processing_time_ms)
    
    def record_status(self, status: str, rule_name: str = None):
        """Record an overall or per-rule verdict."""
        with self.lock:
            self.status_counts[status] += 1
            if rule_name:
                self.rule_status_counts[rule_name][status] += 1
    
    def record_error(self, error_type: str, rule_name: str = None):
        """Count an error by type."""
        with self.lock:
            self.error_counts[error_type] += 1
            if rule_name:
                self.error_counts[f"{rule_name}_{error_type}"] += 1
    
    def record_request(self, endpoint: str, batch_size: int = 1):
        """Count an incoming request."""
        with self.lock:
            self.request_counts[endpoint] += 1
            if batch_size > 1:
                self.batch_sizes.append(batch_size)
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Summarize request processing times."""
        with self.lock:
            if not self.processing_times:
                return {
                    'avg_processing_time_ms': 0.0,
                    'p50_processing_time_ms': 0.0,
                    'p95_processing_time_ms': 0.0,
                    'max_processing_time_ms': 0.0,
                    'min_processing_time_ms': 0.0
                }
            
            times = list(self.processing_times)
            times.sort()
            
            return {
                'avg_processing_time_ms': sum(times) / len(times),
                'p50_processing_time_ms': times[len(times) // 2],
                'p95_processing_time_ms': times[int(len(times) * 0.95)],
                'max_processing_time_ms': max(times),
                'min_processing_time_ms': min(times),
                'total_requests': len(times)
            }
    
    def get_rule_performance_metrics(self) -> Dict[str, Dict[str, float]]:
        """Summarize processing times by rule."""
        with self.lock:
            rule_metrics = {}
            
            for rule_name, times in self.rule_processing_times.items():
                if not times:
                    continue
                
                times_list = list(times)
                times_list.sort()
                
                rule_metrics[rule_name] = {
                    'avg_time_ms': sum(times_list) / len(times_list),
                    'p95_time_ms': times_list[int(len(times_list) * 0.95)],
                    'max_time_ms': max(times_list),
                    'count': len(times_list)
                }
            
            return rule_metrics
    
    def get_status_distribution(self) -> Dict[str, Any]:
        """Summarize overall verdict counts."""
        with self.lock:
            total = sum(self.status_counts.values())
            if total == 0:
                return {'status_distribution': {}, 'total_requests': 0}
            
            distribution = {
                status: count / total * 100
                for status, count in self.status_counts.items()
            }
            
            return {
                'status_distribution': distribution,
                'total_requests': total,
                'status_counts': dict(self.status_counts)
            }
    
    def get_rule_status_distribution(self) -> Dict[str, Dict[str, Any]]:
        """Summarize verdict counts by rule."""
        with self.lock:
            rule_distributions = {}
            
            for rule_name, status_counts in self.rule_status_counts.items():
                total = sum(status_counts.values())
                if total == 0:
                    continue
                
                distribution = {
                    status: count / total * 100
                    for status, count in status_counts.items()
                }
                
                rule_distributions[rule_name] = {
                    'status_distribution': distribution,
                    'total_validations': total,
                    'status_counts': dict(status_counts)
                }
            
            return rule_distributions
    
    def get_error_metrics(self) -> Dict[str, Any]:
        """Summarize errors by type."""
        with self.lock:
            total_errors = sum(self.error_counts.values())
            return {
                'error_counts': dict(self.error_counts),
                'total_errors': total_errors,
                'error_rate': total_errors / max(1, sum(self.status_counts.values())) * 100
            }
    
    def get_throughput_metrics(self) -> Dict[str, Any]:
        """Report request throughput over the observation window."""
        with self.lock:
            uptime = time.time() - self.start_time
            total_requests = sum(self.request_counts.values())
            
            return {
                'requests_per_second': total_requests / max(1, uptime),
                'total_requests': total_requests,
                'uptime_seconds': uptime,
                'endpoint_counts': dict(self.request_counts),
                'avg_batch_size': sum(self.batch_sizes) / max(1, len(self.batch_sizes)) if self.batch_sizes else 1.0
            }
    
    def get_health_metrics(self) -> Dict[str, Any]:
        """Summarize service health from collected metrics."""
        with self.lock:
            recent_times = list(self.processing_times)[-10:] if len(self.processing_times) >= 10 else list(self.processing_times)
            
            if not recent_times:
                return {
                    'health_status': 'unknown',
                    'recent_avg_time_ms': 0.0,
                    'error_rate': 0.0
                }
            
            recent_avg = sum(recent_times) / len(recent_times)
            
            total_errors = sum(self.error_counts.values())
            total_requests = sum(self.status_counts.values())
            error_rate = total_errors / max(1, total_requests) * 100
            
            if error_rate > 10:
                health_status = 'degraded'
            elif error_rate > 5:
                health_status = 'warning'
            elif recent_avg > 1000:
                health_status = 'degraded'
            else:
                health_status = 'healthy'
            
            return {
                'health_status': health_status,
                'recent_avg_time_ms': recent_avg,
                'error_rate': error_rate,
                'last_reset': datetime.fromtimestamp(self.last_reset).isoformat()
            }
    
    def reset_metrics(self):
        """Clear counters, timing samples, and cached summaries."""
        with self.lock:
            self.processing_times.clear()
            self.rule_processing_times.clear()
            self.status_counts.clear()
            self.rule_status_counts.clear()
            self.error_counts.clear()
            self.request_counts.clear()
            self.batch_sizes.clear()
            self.last_reset = time.time()
            self._cache.clear()
    
    def _get_cached_or_compute(self, key: str, compute_func, *args, **kwargs):
        """Reuse a fresh metric summary or compute it again."""
        current_time = time.time()
        
        if key in self._cache:
            cached_value, cached_time = self._cache[key]
            if current_time - cached_time < self._cache_ttl:
                return cached_value
        
        value = compute_func(*args, **kwargs)
        self._cache[key] = (value, current_time)
        
        self._cleanup_cache(current_time)
        
        return value
    
    def _cleanup_cache(self, current_time: float):
        """Evict expired metric summaries."""
        expired_keys = [
            key for key, (_, cached_time) in self._cache.items()
            if current_time - cached_time >= self._cache_ttl
        ]
        for key in expired_keys:
            del self._cache[key]
    
    def get_all_metrics(self) -> Dict[str, Any]:
        """Return all metric summaries."""
        return {
            'performance': self.get_performance_metrics(),
            'rule_performance': self.get_rule_performance_metrics(),
            'status_distribution': self.get_status_distribution(),
            'rule_status_distribution': self.get_rule_status_distribution(),
            'errors': self.get_error_metrics(),
            'throughput': self.get_throughput_metrics(),
            'health': self.get_health_metrics(),
            'timestamp': datetime.utcnow().isoformat()
        }


metrics_collector = MetricsCollector()






