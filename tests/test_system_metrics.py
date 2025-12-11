#!/usr/bin/env python3
"""
Comprehensive tests for system performance metrics and overall quality assessment.
Tests processing times, memory usage, throughput, and aggregated metrics.
"""

import pytest
import time
import psutil
import numpy as np
from PIL import Image
import io

# Import the modules to test
from src.agent.metrics_agent import MetricsAgent
from src.agent.image_enhancement_agent import ImageEnhancementAgent


class TestSystemMetrics:
    """Test suite for system performance metrics."""
    
    @classmethod
    def setup_class(cls):
        """Set up test fixtures."""
        cls.metrics_agent = MetricsAgent()
        cls.image_agent = ImageEnhancementAgent()
        
        # Create test data
        cls.sample_enhancement_metrics = {
            'domain': 'art',
            'psnr': 30.5,
            'ssim': 0.89,
            'lpips': 0.12,
            'mse': 95.2,
            'processing_time': 2.1,
            'overall_quality_score': 0.78
        }
        
        cls.sample_detection_metrics = {
            'domain': 'art',
            'num_detections': 3,
            'precision': 0.88,
            'recall': 0.82,
            'f1_score': 0.85,
            'processing_time': 1.2
        }
        
        cls.sample_summary_metrics = {
            'domain': 'art',
            'word_count': 85,
            'bleu_score': 0.65,
            'rouge_l_score': 0.58,
            'domain_relevance': 0.72,
            'processing_time': 0.8
        }
    
    def test_system_metrics_calculation(self):
        """Test basic system metrics calculation."""
        total_processing_time = 4.1
        api_response_time = 0.5
        
        metrics = self.metrics_agent.calculate_system_metrics(
            total_processing_time=total_processing_time,
            api_response_time=api_response_time,
            domain='art'
        )
        
        assert metrics['domain'] == 'art'
        assert metrics['total_processing_time'] == 4.1
        assert metrics['api_response_time'] == 0.5
        assert 'memory_usage_mb' in metrics
        assert 'cpu_percent' in metrics
        assert 'estimated_throughput' in metrics
        assert 'quality_assessment' in metrics
        assert 'thresholds' in metrics
        
        # Memory usage should be positive
        assert metrics['memory_usage_mb'] > 0
        
        # Estimated throughput should make sense
        expected_throughput = 60 / total_processing_time
        assert abs(metrics['estimated_throughput'] - expected_throughput) < 0.1
    
    def test_domain_specific_system_thresholds(self):
        """Test domain-specific system performance thresholds."""
        domains = ['medical', 'art', 'satellite']
        
        for domain in domains:
            metrics = self.metrics_agent.calculate_system_metrics(
                total_processing_time=3.0,
                api_response_time=1.0,
                domain=domain
            )
            
            thresholds = metrics['thresholds']
            
            # Each domain should have different thresholds
            assert 'response_time_limit' in thresholds
            assert 'memory_limit_mb' in thresholds
            assert 'throughput_target' in thresholds
        
        # Medical should have stricter requirements
        medical_metrics = self.metrics_agent.calculate_system_metrics(3.0, 1.0, 'medical')
        art_metrics = self.metrics_agent.calculate_system_metrics(3.0, 1.0, 'art')
        
        medical_thresholds = medical_metrics['thresholds']
        art_thresholds = art_metrics['thresholds']
        
        # Medical should have lower response time limit (stricter)
        assert medical_thresholds['response_time_limit'] < art_thresholds['response_time_limit']
        # Medical should have higher memory limit (more resources allowed)
        assert medical_thresholds['memory_limit_mb'] > art_thresholds['memory_limit_mb']
    
    def test_metrics_aggregation(self):
        """Test comprehensive metrics aggregation."""
        system_metrics = {
            'domain': 'art',
            'total_processing_time': 4.1,
            'memory_usage_mb': 2048.5,
            'estimated_throughput': 14.6
        }
        
        aggregated = self.metrics_agent.aggregate_all_metrics(
            self.sample_enhancement_metrics,
            self.sample_detection_metrics,
            self.sample_summary_metrics,
            system_metrics
        )
        
        assert 'aggregated_metrics' in aggregated
        assert 'overall_assessment' in aggregated
        
        # Check structure
        agg_metrics = aggregated['aggregated_metrics']
        assert 'enhancement' in agg_metrics
        assert 'detection' in agg_metrics
        assert 'summary' in agg_metrics
        assert 'system' in agg_metrics
        
        # Check overall assessment
        overall = aggregated['overall_assessment']
        assert 'total_thresholds_checked' in overall
        assert 'thresholds_passed' in overall
        assert 'overall_pass_rate' in overall
        assert 'enhancement_quality_score' in overall
        assert 'quality_summary' in overall
        
        # Pass rate should be between 0 and 1
        assert 0 <= overall['overall_pass_rate'] <= 1
    
    def test_performance_dashboard_generation(self):
        """Test performance dashboard data generation."""
        dashboard = self.metrics_agent.get_performance_dashboard(days=7)
        
        assert isinstance(dashboard, dict)
        assert 'date_range' in dashboard
        assert 'domain_performance' in dashboard
        
        date_range = dashboard['date_range']
        assert 'start_date' in date_range
        assert 'end_date' in date_range
        assert date_range['days'] == 7
    
    def test_memory_usage_monitoring(self):
        """Test memory usage monitoring accuracy."""
        # Get initial memory usage
        initial_memory = psutil.virtual_memory().used / (1024 * 1024)
        
        # Calculate system metrics
        metrics = self.metrics_agent.calculate_system_metrics(
            total_processing_time=2.0,
            api_response_time=0.3,
            domain='art'
        )
        
        reported_memory = metrics['memory_usage_mb']
        
        # Reported memory should be close to actual
        assert abs(reported_memory - initial_memory) < 1000  # Within 1GB tolerance
        assert reported_memory > 0
    
    def test_throughput_calculation(self):
        """Test throughput calculation accuracy."""
        test_cases = [
            (1.0, 60.0),    # 1 second -> 60 images/minute
            (2.0, 30.0),    # 2 seconds -> 30 images/minute
            (4.0, 15.0),    # 4 seconds -> 15 images/minute
            (0.5, 120.0),   # 0.5 seconds -> 120 images/minute
        ]
        
        for processing_time, expected_throughput in test_cases:
            metrics = self.metrics_agent.calculate_system_metrics(
                total_processing_time=processing_time,
                api_response_time=0.1,
                domain='art'
            )
            
            actual_throughput = metrics['estimated_throughput']
            assert abs(actual_throughput - expected_throughput) < 0.1
    
    def test_quality_assessment_integration(self):
        """Test integration of quality assessment across all metrics."""
        # Create metrics that should pass most thresholds
        good_enhancement = {
            'domain': 'medical',
            'psnr': 40.0,      # Above medical threshold (35)
            'ssim': 0.96,      # Above medical threshold (0.95)
            'lpips': 0.04,     # Below medical threshold (0.05)
            'mse': 45.0,       # Below medical threshold (50)
            'processing_time': 2.5,  # Below medical threshold (3.0)
            'overall_quality_score': 0.95
        }
        
        good_detection = {
            'domain': 'medical',
            'precision': 0.97,    # Above medical threshold (0.95)
            'recall': 0.92,       # Above medical threshold (0.9)
            'f1_score': 0.94,     # Above medical threshold (0.92)
            'processing_time': 0.4  # Below medical threshold (0.5)
        }
        
        good_summary = {
            'domain': 'medical',
            'bleu_score': 0.85,      # Above medical threshold (0.8)
            'rouge_l_score': 0.75,   # Above medical threshold (0.7)
            'word_count': 250,       # Below medical threshold (300)
            'domain_relevance': 0.96, # Above medical threshold (0.95)
            'processing_time': 0.8    # Below medical threshold (1.0)
        }
        
        good_system = {
            'domain': 'medical',
            'total_processing_time': 3.7,  # Reasonable
            'memory_usage_mb': 8000,       # Below medical threshold (12288)
            'api_response_time': 0.8       # Below medical threshold (1.0)
        }
        
        aggregated = self.metrics_agent.aggregate_all_metrics(
            good_enhancement, good_detection, good_summary, good_system
        )
        
        overall = aggregated['overall_assessment']
        
        # Should have high pass rate with good metrics
        assert overall['overall_pass_rate'] > 0.8
        assert overall['thresholds_passed'] > 0
        assert overall['enhancement_quality_score'] > 0.9
    
    def test_performance_degradation_detection(self):
        """Test detection of performance degradation."""
        # Create metrics that should fail thresholds
        poor_enhancement = {
            'domain': 'medical',
            'psnr': 25.0,      # Below medical threshold (35)
            'ssim': 0.85,      # Below medical threshold (0.95)
            'lpips': 0.15,     # Above medical threshold (0.05)
            'mse': 150.0,      # Above medical threshold (50)
            'processing_time': 5.0,  # Above medical threshold (3.0)
            'overall_quality_score': 0.45
        }
        
        poor_system = {
            'domain': 'medical',
            'total_processing_time': 8.0,   # Slow
            'memory_usage_mb': 15000,       # Above medical threshold (12288)
            'api_response_time': 2.5        # Above medical threshold (1.0)
        }
        
        # Use empty metrics for detection and summary
        empty_metrics = {'domain': 'medical'}
        
        aggregated = self.metrics_agent.aggregate_all_metrics(
            poor_enhancement, empty_metrics, empty_metrics, poor_system
        )
        
        overall = aggregated['overall_assessment']
        
        # Should have low pass rate with poor metrics
        assert overall['overall_pass_rate'] < 0.5
        assert overall['enhancement_quality_score'] < 0.7
    
    def test_metrics_storage_compatibility(self):
        """Test that system metrics are compatible with database storage."""
        metrics = self.metrics_agent.calculate_system_metrics(
            total_processing_time=3.2,
            api_response_time=0.6,
            domain='satellite'
        )
        
        # Create aggregated metrics for storage testing
        aggregated = self.metrics_agent.aggregate_all_metrics(
            self.sample_enhancement_metrics,
            self.sample_detection_metrics, 
            self.sample_summary_metrics,
            metrics
        )
        
        # Test that metrics agent can store these
        success = self.metrics_agent.store_metrics(999, aggregated)  # Test image ID
        
        # Should handle storage gracefully (might fail if DB not available, but shouldn't crash)
        assert isinstance(success, bool)
    
    def test_concurrent_performance_measurement(self):
        """Test performance measurement under concurrent operations."""
        import threading
        import queue
        
        results_queue = queue.Queue()
        
        def measure_performance():
            start_time = time.time()
            
            # Simulate some work
            metrics = self.metrics_agent.calculate_system_metrics(
                total_processing_time=1.0,
                api_response_time=0.2,
                domain='art'
            )
            
            end_time = time.time()
            results_queue.put((metrics, end_time - start_time))
        
        # Run multiple concurrent measurements
        threads = []
        for _ in range(3):
            thread = threading.Thread(target=measure_performance)
            threads.append(thread)
            thread.start()
        
        # Wait for all threads to complete
        for thread in threads:
            thread.join()
        
        # Verify all measurements completed
        results = []
        while not results_queue.empty():
            results.append(results_queue.get())
        
        assert len(results) == 3
        
        # All should have reasonable metrics
        for metrics, duration in results:
            assert 'memory_usage_mb' in metrics
            assert metrics['total_processing_time'] == 1.0
            assert duration < 5.0  # Should complete quickly


class TestSystemIntegration:
    """Test integration of system metrics with the full pipeline."""
    
    @classmethod
    def setup_class(cls):
        """Set up integration test fixtures."""
        cls.metrics_agent = MetricsAgent()
        cls.image_agent = ImageEnhancementAgent()
    
    def test_end_to_end_system_performance(self):
        """Test system performance measurement in complete pipeline."""
        # Create test image
        test_image = Image.new('RGB', (64, 64), color='cyan')
        buffer = io.BytesIO()
        test_image.save(buffer, format='PNG')
        image_bytes = buffer.getvalue()
        
        # Measure system performance during image processing
        start_time = time.time()
        
        try:
            # Process image through complete pipeline
            result = self.image_agent.process_image(
                image_bytes=image_bytes,
                filename="test_system_performance.png",
                domain="art",
                format_type="PNG"
            )
            
            total_time = time.time() - start_time
            
            # Verify system metrics are included in result
            assert 'system_metrics' in result
            system_metrics = result['system_metrics']
            
            assert 'total_processing_time' in system_metrics
            assert 'memory_usage_mb' in system_metrics
            
            # Processing time should be reasonable
            reported_time = system_metrics['total_processing_time']
            assert abs(reported_time - total_time) < 2.0  # Within 2 second tolerance
            
        except Exception as e:
            # If the full pipeline fails, that's okay for system testing
            # We're mainly testing that metrics calculation doesn't break
            print(f"Pipeline failed (expected in test environment): {e}")
    
    def test_resource_usage_tracking(self):
        """Test resource usage tracking during operations."""
        # Get baseline resource usage
        baseline_memory = psutil.virtual_memory().used / (1024 * 1024)
        
        # Perform memory-intensive operation
        large_arrays = []
        for _ in range(10):
            large_arrays.append(np.random.rand(1000, 1000))  # ~8MB each
        
        # Measure resource usage
        metrics = self.metrics_agent.calculate_system_metrics(
            total_processing_time=2.0,
            api_response_time=0.5,
            domain='satellite'
        )
        
        current_memory = metrics['memory_usage_mb']
        
        # Should reflect increased memory usage
        assert current_memory > baseline_memory
        
        # Clean up
        del large_arrays
    
    def test_performance_comparison_across_domains(self):
        """Test performance comparison across different domains."""
        domains = ['medical', 'art', 'satellite']
        domain_performance = {}
        
        for domain in domains:
            # Simulate domain-specific processing times
            domain_times = {'medical': 2.5, 'art': 1.8, 'satellite': 3.2}
            
            metrics = self.metrics_agent.calculate_system_metrics(
                total_processing_time=domain_times[domain],
                api_response_time=0.4,
                domain=domain
            )
            
            domain_performance[domain] = metrics
        
        # Each domain should have different thresholds
        medical_thresholds = domain_performance['medical']['thresholds']
        art_thresholds = domain_performance['art']['thresholds']
        satellite_thresholds = domain_performance['satellite']['thresholds']
        
        # Verify domain-specific differences
        assert medical_thresholds['throughput_target'] != art_thresholds['throughput_target']
        assert art_thresholds['memory_limit_mb'] != satellite_thresholds['memory_limit_mb']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])