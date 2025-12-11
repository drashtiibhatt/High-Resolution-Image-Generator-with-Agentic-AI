#!/usr/bin/env python3
"""
Comprehensive tests for object detection metrics.
Tests precision, recall, F1, mAP, IoU calculations and domain-specific performance.
"""

import pytest
import numpy as np
from PIL import Image
import io
import time

# Import the modules to test
from src.agent.detect import YOLOv8Detector
from src.agent.metrics_agent import MetricsAgent


class TestDetectionMetrics:
    """Test suite for object detection metrics."""
    
    @classmethod
    def setup_class(cls):
        """Set up test fixtures."""
        cls.detector = YOLOv8Detector()
        cls.metrics_agent = MetricsAgent()
        
        # Create test images
        cls.test_images = {}
        
        # Simple test image
        test_img = Image.new('RGB', (416, 416), color='green')
        buffer = io.BytesIO()
        test_img.save(buffer, format='PNG')
        cls.test_images['simple'] = buffer.getvalue()
        
        # Complex test image (larger)
        complex_img = Image.new('RGB', (640, 480), color='blue')
        buffer = io.BytesIO()
        complex_img.save(buffer, format='PNG')
        cls.test_images['complex'] = buffer.getvalue()
    
    def test_basic_object_detection(self):
        """Test basic object detection functionality."""
        detections = self.detector.detect_objects(self.test_images['simple'])
        
        assert isinstance(detections, list)
        # Each detection should have required fields
        for detection in detections:
            assert 'class_name' in detection
            assert 'confidence' in detection
            assert 'bbox_x' in detection
            assert 'bbox_y' in detection
            assert 'bbox_width' in detection
            assert 'bbox_height' in detection
            assert 'detection_time' in detection
    
    def test_domain_specific_detection(self):
        """Test detection with domain-specific settings."""
        domains = ['art', 'medical', 'satellite']
        
        for domain in domains:
            detections = self.detector.detect_objects(
                self.test_images['simple'], 
                domain=domain
            )
            
            assert isinstance(detections, list)
            
            # Check that detections are filtered by domain classes
            domain_classes = self.detector.domain_classes[domain]
            for detection in detections:
                assert detection['class_name'] in domain_classes
    
    def test_confidence_threshold_filtering(self):
        """Test confidence threshold filtering."""
        # Test with high confidence threshold
        high_conf_detections = self.detector.detect_objects(
            self.test_images['simple'], 
            confidence_threshold=0.9
        )
        
        # Test with low confidence threshold
        low_conf_detections = self.detector.detect_objects(
            self.test_images['simple'], 
            confidence_threshold=0.1
        )
        
        # All high confidence detections should have confidence >= 0.9
        for detection in high_conf_detections:
            assert detection['confidence'] >= 0.9
        
        # Low threshold should generally give more or equal detections
        assert len(low_conf_detections) >= len(high_conf_detections)
    
    def test_detection_metrics_calculation(self):
        """Test comprehensive detection metrics calculation."""
        # Create sample detections
        detections = [
            {'class_name': 'car', 'confidence': 0.85, 'bbox_x': 10, 'bbox_y': 10, 'bbox_width': 50, 'bbox_height': 30},
            {'class_name': 'person', 'confidence': 0.92, 'bbox_x': 100, 'bbox_y': 50, 'bbox_width': 40, 'bbox_height': 80},
            {'class_name': 'car', 'confidence': 0.78, 'bbox_x': 200, 'bbox_y': 150, 'bbox_width': 60, 'bbox_height': 35}
        ]
        
        metrics = self.detector.calculate_detection_metrics(
            detections=detections,
            processing_time=1.5
        )
        
        assert metrics['num_detections'] == 3
        assert metrics['processing_time'] == 1.5
        assert 0 <= metrics['avg_confidence'] <= 1
        assert 'high_confidence_count' in metrics
        assert 'low_confidence_count' in metrics
        assert 'class_distribution' in metrics
        
        # Check class distribution
        expected_classes = {'car': 2, 'person': 1}
        assert metrics['class_distribution'] == expected_classes
    
    def test_detection_with_ground_truth(self):
        """Test detection metrics with ground truth annotations."""
        # Sample detections
        detections = [
            {'class_name': 'car', 'confidence': 0.85, 'bbox_x': 10, 'bbox_y': 10, 'bbox_width': 50, 'bbox_height': 30},
            {'class_name': 'person', 'confidence': 0.92, 'bbox_x': 100, 'bbox_y': 50, 'bbox_width': 40, 'bbox_height': 80}
        ]
        
        # Sample ground truth (matching detections)
        ground_truth = [
            {'class_name': 'car', 'bbox_x': 15, 'bbox_y': 12, 'bbox_width': 48, 'bbox_height': 28},
            {'class_name': 'person', 'bbox_x': 105, 'bbox_y': 55, 'bbox_width': 38, 'bbox_height': 75}
        ]
        
        metrics = self.detector.calculate_detection_metrics(
            detections=detections,
            ground_truth=ground_truth,
            processing_time=1.0
        )
        
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'avg_iou' in metrics
        
        # With good matches, metrics should be reasonable
        if metrics['precision'] is not None:
            assert 0 <= metrics['precision'] <= 1
        if metrics['recall'] is not None:
            assert 0 <= metrics['recall'] <= 1
        if metrics['f1_score'] is not None:
            assert 0 <= metrics['f1_score'] <= 1
    
    def test_iou_calculation(self):
        """Test IoU calculation accuracy."""
        # Test perfect overlap
        iou_perfect = self.detector._calculate_iou(0, 0, 100, 100, 0, 0, 100, 100)
        assert abs(iou_perfect - 1.0) < 0.001
        
        # Test no overlap
        iou_none = self.detector._calculate_iou(0, 0, 50, 50, 100, 100, 50, 50)
        assert abs(iou_none - 0.0) < 0.001
        
        # Test partial overlap
        iou_partial = self.detector._calculate_iou(0, 0, 100, 100, 50, 50, 100, 100)
        assert 0 < iou_partial < 1
        
        # Known case: 50x50 overlap of two 100x100 boxes
        # Intersection = 50*50 = 2500, Union = 100*100 + 100*100 - 2500 = 17500
        # IoU = 2500/17500 = 1/7 ≈ 0.143
        expected_iou = 2500 / 17500
        assert abs(iou_partial - expected_iou) < 0.01
    
    def test_precision_recall_calculation(self):
        """Test precision and recall calculation logic."""
        # Perfect case: all detections match ground truth
        detections = [
            {'class_name': 'car', 'confidence': 0.9, 'bbox_x': 0, 'bbox_y': 0, 'bbox_width': 100, 'bbox_height': 100}
        ]
        ground_truth = [
            {'class_name': 'car', 'bbox_x': 0, 'bbox_y': 0, 'bbox_width': 100, 'bbox_height': 100}
        ]
        
        precision, recall, f1, avg_iou = self.detector._calculate_precision_recall(detections, ground_truth)
        
        assert precision == 1.0  # All detections are correct
        assert recall == 1.0     # All ground truth objects detected
        assert f1 == 1.0         # Perfect F1 score
        assert avg_iou == 1.0    # Perfect overlap
        
        # False positive case: detection without ground truth
        detections_fp = [
            {'class_name': 'car', 'confidence': 0.9, 'bbox_x': 0, 'bbox_y': 0, 'bbox_width': 100, 'bbox_height': 100},
            {'class_name': 'person', 'confidence': 0.8, 'bbox_x': 200, 'bbox_y': 200, 'bbox_width': 50, 'bbox_height': 100}
        ]
        ground_truth_fp = [
            {'class_name': 'car', 'bbox_x': 0, 'bbox_y': 0, 'bbox_width': 100, 'bbox_height': 100}
        ]
        
        precision_fp, recall_fp, f1_fp, _ = self.detector._calculate_precision_recall(detections_fp, ground_truth_fp)
        
        assert precision_fp == 0.5  # 1 TP, 1 FP
        assert recall_fp == 1.0     # 1 TP, 0 FN
        assert abs(f1_fp - (2 * 0.5 * 1.0 / (0.5 + 1.0))) < 0.001  # F1 = 2*P*R/(P+R)
    
    def test_detect_with_metrics_integration(self):
        """Test detection with comprehensive metrics integration."""
        detections, metrics = self.detector.detect_with_metrics(
            self.test_images['simple'],
            domain='art',
            confidence_threshold=0.5
        )
        
        assert isinstance(detections, list)
        assert isinstance(metrics, dict)
        
        # Check metrics structure
        assert metrics['domain'] == 'art'
        assert metrics['confidence_threshold'] == 0.5
        assert metrics['model_used'] == self.detector.model_name
        assert 'num_detections' in metrics
        assert 'processing_time' in metrics
        assert 'avg_confidence' in metrics
    
    def test_domain_specific_confidence_thresholds(self):
        """Test domain-specific confidence threshold recommendations."""
        medical_threshold = self.detector.get_domain_specific_confidence_threshold('medical')
        art_threshold = self.detector.get_domain_specific_confidence_threshold('art')
        satellite_threshold = self.detector.get_domain_specific_confidence_threshold('satellite')
        
        # Medical should have highest threshold for accuracy
        assert medical_threshold > art_threshold
        assert medical_threshold > satellite_threshold
        
        # Check specific expected values
        assert medical_threshold == 0.8
        assert art_threshold == 0.5
        assert satellite_threshold == 0.6
    
    def test_detection_validation(self):
        """Test detection validation and filtering."""
        # Create sample detections with various confidence levels
        detections = [
            {'class_name': 'car', 'confidence': 0.95},
            {'class_name': 'person', 'confidence': 0.85},
            {'class_name': 'bike', 'confidence': 0.45},
            {'class_name': 'dog', 'confidence': 0.25},
            {'class_name': 'cat', 'confidence': 0.90}
        ]
        
        # Test filtering with minimum confidence
        valid_detections = self.detector.validate_detections(
            detections, 'art', min_confidence=0.5
        )
        
        # Should keep only detections with confidence >= 0.5
        expected_count = 3  # car, person, cat
        assert len(valid_detections) == expected_count
        
        for detection in valid_detections:
            assert detection['confidence'] >= 0.5
        
        # Test medical domain validation (higher threshold)
        medical_valid = self.detector.validate_detections(
            detections, 'medical', min_confidence=0.5
        )
        
        # Medical domain should apply additional filtering
        for detection in medical_valid:
            assert detection['confidence'] >= 0.7  # Medical domain requirement
    
    def test_detection_summary_generation(self):
        """Test detection summary generation."""
        # Test with no detections
        empty_summary = self.detector.get_detection_summary([], 'art')
        assert 'No objects detected' in empty_summary
        
        # Test with single detection
        single_detection = [
            {'class_name': 'car', 'confidence': 0.85}
        ]
        single_summary = self.detector.get_detection_summary(single_detection, 'art')
        assert 'Detected 1 car' in single_summary
        assert 'digital artwork' in single_summary
        
        # Test with multiple detections
        multiple_detections = [
            {'class_name': 'car', 'confidence': 0.85},
            {'class_name': 'car', 'confidence': 0.78},
            {'class_name': 'person', 'confidence': 0.92}
        ]
        multiple_summary = self.detector.get_detection_summary(multiple_detections, 'medical')
        assert 'Detected 2 cars and 1 person' in multiple_summary
        assert 'medical image' in multiple_summary
        assert 'Average detection confidence' in multiple_summary
    
    def test_detection_visualization(self):
        """Test detection with visualization output."""
        detections, visualized_bytes = self.detector.detect_with_visualization(
            self.test_images['simple'],
            domain='art',
            confidence_threshold=0.5
        )
        
        assert isinstance(detections, list)
        assert isinstance(visualized_bytes, bytes)
        assert len(visualized_bytes) > 0
        
        # Verify we can load the visualized image
        visualized_image = Image.open(io.BytesIO(visualized_bytes))
        assert visualized_image.size[0] > 0
        assert visualized_image.size[1] > 0
    
    def test_metrics_agent_detection_calculation(self):
        """Test metrics agent detection metrics calculation."""
        # Sample detection data
        detections = [
            {'class_name': 'car', 'confidence': 0.85},
            {'class_name': 'person', 'confidence': 0.92},
            {'class_name': 'bicycle', 'confidence': 0.67}
        ]
        
        for domain in ['medical', 'art', 'satellite']:
            metrics = self.metrics_agent.calculate_detection_metrics(
                detections=detections,
                ground_truth=None,
                domain=domain,
                processing_time=1.2
            )
            
            assert metrics['domain'] == domain
            assert metrics['num_detections'] == 3
            assert metrics['processing_time'] == 1.2
            assert 'avg_confidence' in metrics
            assert 'class_distribution' in metrics
            assert 'quality_assessment' in metrics
            assert 'thresholds' in metrics
    
    def test_detection_edge_cases(self):
        """Test detection handling of edge cases."""
        # Test with very small image
        small_img = Image.new('RGB', (32, 32), color='red')
        buffer = io.BytesIO()
        small_img.save(buffer, format='PNG')
        small_bytes = buffer.getvalue()
        
        detections = self.detector.detect_objects(small_bytes)
        assert isinstance(detections, list)  # Should not crash
        
        # Test with invalid confidence threshold
        detections = self.detector.detect_objects(
            self.test_images['simple'], 
            confidence_threshold=1.5  # Invalid (>1)
        )
        # Should still work (YOLOv8 should handle it)
        assert isinstance(detections, list)


class TestDetectionIntegration:
    """Test integration between detection and metrics systems."""
    
    @classmethod
    def setup_class(cls):
        """Set up integration test fixtures."""
        cls.detector = YOLOv8Detector()
        cls.metrics_agent = MetricsAgent()
    
    def test_end_to_end_detection_pipeline(self):
        """Test complete detection pipeline with metrics."""
        # Create test image
        test_image = Image.new('RGB', (320, 240), color='yellow')
        buffer = io.BytesIO()
        test_image.save(buffer, format='PNG')
        image_bytes = buffer.getvalue()
        
        # Detect objects with metrics
        detections, metrics = self.detector.detect_with_metrics(
            image_bytes, 
            domain='satellite',
            confidence_threshold=0.6
        )
        
        # Verify integration
        assert isinstance(detections, list)
        assert isinstance(metrics, dict)
        assert metrics['domain'] == 'satellite'
        assert metrics['confidence_threshold'] == 0.6
        
        # Test metrics aggregation compatibility
        if detections:  # Only test if we have detections
            # Calculate comprehensive metrics using metrics agent
            comprehensive_metrics = self.metrics_agent.calculate_detection_metrics(
                detections=detections,
                domain='satellite',
                processing_time=metrics['processing_time']
            )
            
            assert comprehensive_metrics['domain'] == 'satellite'
            assert 'thresholds' in comprehensive_metrics
            
            # Satellite domain specific thresholds
            thresholds = comprehensive_metrics['thresholds']
            assert thresholds['precision_target'] == 0.8
            assert thresholds['recall_target'] == 0.8
    
    def test_cross_domain_performance_comparison(self):
        """Test performance comparison across domains."""
        domains = ['medical', 'art', 'satellite']
        image_bytes = self.detector._preprocess_image(
            Image.new('RGB', (256, 256), color='purple').tobytes()
        )
        
        domain_results = {}
        
        for domain in domains:
            # Get domain-specific threshold
            threshold = self.detector.get_domain_specific_confidence_threshold(domain)
            
            # Simulate detection metrics for comparison
            sample_detections = [
                {'class_name': 'object1', 'confidence': 0.9},
                {'class_name': 'object2', 'confidence': 0.7}
            ]
            
            metrics = self.metrics_agent.calculate_detection_metrics(
                detections=sample_detections,
                domain=domain,
                processing_time=1.0
            )
            
            domain_results[domain] = {
                'threshold': threshold,
                'metrics': metrics
            }
        
        # Verify domain differences
        assert domain_results['medical']['threshold'] > domain_results['art']['threshold']
        assert domain_results['medical']['metrics']['thresholds']['precision_target'] > \
               domain_results['art']['metrics']['thresholds']['precision_target']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])