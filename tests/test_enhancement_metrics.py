#!/usr/bin/env python3
"""
Comprehensive tests for image enhancement metrics.
Tests PSNR, SSIM, LPIPS, MSE calculations and domain-specific thresholds.
"""

import pytest
import numpy as np
from PIL import Image
import io
import torch
import tempfile
import os

# Import the modules to test
from src.enhancement.esrgan import ESRGANEnhancer
from src.agent.metrics_agent import MetricsAgent


class TestEnhancementMetrics:
    """Test suite for image enhancement metrics."""
    
    @classmethod
    def setup_class(cls):
        """Set up test fixtures."""
        cls.enhancer = ESRGANEnhancer()
        cls.metrics_agent = MetricsAgent()
        
        # Create test images
        cls.test_images = {}
        
        # Original low-res image (64x64)
        original_img = Image.new('RGB', (64, 64), color='red')
        buffer = io.BytesIO()
        original_img.save(buffer, format='PNG')
        cls.test_images['original'] = buffer.getvalue()
        
        # Enhanced image (256x256)
        enhanced_img = Image.new('RGB', (256, 256), color='red')
        buffer = io.BytesIO()
        enhanced_img.save(buffer, format='PNG')
        cls.test_images['enhanced'] = buffer.getvalue()
        
        # Reference high-quality image
        reference_img = Image.new('RGB', (256, 256), color='red')
        buffer = io.BytesIO()
        reference_img.save(buffer, format='PNG')
        cls.test_images['reference'] = buffer.getvalue()
    
    def test_esrgan_enhancement_basic(self):
        """Test basic ESRGAN enhancement functionality."""
        enhanced_bytes, metrics = self.enhancer.enhance_image(self.test_images['original'])
        
        assert enhanced_bytes is not None
        assert isinstance(metrics, dict)
        assert 'processing_time' in metrics
        assert 'original_size' in metrics
        assert 'enhanced_size' in metrics
        assert 'scale_factor' in metrics
    
    def test_esrgan_enhancement_with_reference(self):
        """Test ESRGAN enhancement with reference image for metrics."""
        enhanced_bytes, metrics = self.enhancer.enhance_image(
            self.test_images['original'], 
            self.test_images['reference']
        )
        
        assert enhanced_bytes is not None
        assert 'psnr' in metrics or 'ref_psnr' in metrics
        assert 'ssim' in metrics or 'ref_ssim' in metrics
    
    def test_comprehensive_metrics_calculation(self):
        """Test comprehensive metrics calculation."""
        # Create test numpy arrays
        original = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        enhanced = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        
        metrics = self.enhancer.calculate_comprehensive_metrics(original, enhanced)
        
        assert 'psnr' in metrics
        assert 'ssim' in metrics
        assert 'mse' in metrics
        # LPIPS might be None if model not available
        assert 'lpips' in metrics
        
        # Check metric ranges
        assert isinstance(metrics['psnr'], (int, float, type(None)))
        assert isinstance(metrics['ssim'], (int, float, type(None)))
        assert isinstance(metrics['mse'], (int, float, type(None)))
    
    def test_domain_specific_enhancement(self):
        """Test domain-specific enhancement settings."""
        domains = ['medical', 'art', 'satellite']
        
        for domain in domains:
            enhanced_bytes, metrics = self.enhancer.enhance_for_domain(
                self.test_images['original'], domain
            )
            
            assert enhanced_bytes is not None
            assert metrics['domain'] == domain
            assert 'domain_optimization' in metrics
    
    def test_metrics_agent_enhancement_calculation(self):
        """Test metrics agent enhancement metrics calculation."""
        # Create test images
        original = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        enhanced = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        for domain in ['medical', 'art', 'satellite']:
            metrics = self.metrics_agent.calculate_enhancement_metrics(
                original_image=original,
                enhanced_image=enhanced,
                domain=domain,
                processing_time=1.5
            )
            
            assert metrics['domain'] == domain
            assert 'psnr' in metrics
            assert 'ssim' in metrics
            assert 'processing_time' in metrics
            assert 'quality_assessment' in metrics
            assert 'thresholds' in metrics
            assert 'overall_quality_score' in metrics
    
    def test_domain_specific_thresholds(self):
        """Test domain-specific threshold validation."""
        # Test with perfect match (should get good scores)
        original = np.ones((50, 50, 3), dtype=np.uint8) * 100
        enhanced = np.ones((50, 50, 3), dtype=np.uint8) * 100  # Identical
        
        medical_metrics = self.metrics_agent.calculate_enhancement_metrics(
            original, enhanced, 'medical', 1.0
        )
        
        art_metrics = self.metrics_agent.calculate_enhancement_metrics(
            original, enhanced, 'art', 1.0
        )
        
        # Check that different domains have different thresholds
        assert medical_metrics['thresholds']['psnr_target'] != art_metrics['thresholds']['psnr_target']
        assert medical_metrics['thresholds']['ssim_target'] != art_metrics['thresholds']['ssim_target']
        
        # Medical should have higher thresholds
        assert medical_metrics['thresholds']['psnr_target'] > art_metrics['thresholds']['psnr_target']
    
    def test_quality_assessment_validation(self):
        """Test quality assessment against thresholds."""
        # Create a high-quality scenario
        original = np.ones((30, 30, 3), dtype=np.uint8) * 128
        enhanced = original.copy()  # Perfect match
        
        metrics = self.metrics_agent.calculate_enhancement_metrics(
            original, enhanced, 'art', 0.5
        )
        
        quality_assessment = metrics['quality_assessment']
        
        # With identical images, most thresholds should be met
        assert quality_assessment['psnr_meets_threshold'] is True
        assert quality_assessment['ssim_meets_threshold'] is True
        assert quality_assessment['time_meets_threshold'] is True
    
    def test_metrics_with_different_sizes(self):
        """Test metrics calculation with different image sizes."""
        # Test with images of different sizes
        original = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
        enhanced = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        
        metrics = self.metrics_agent.calculate_enhancement_metrics(
            original, enhanced, 'art', 1.0
        )
        
        # Should handle size differences gracefully
        assert 'psnr' in metrics
        assert 'ssim' in metrics
        assert not metrics.get('error')
    
    def test_metrics_error_handling(self):
        """Test metrics calculation error handling."""
        # Test with invalid data
        original = np.array([])  # Empty array
        enhanced = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
        
        metrics = self.metrics_agent.calculate_enhancement_metrics(
            original, enhanced, 'art', 1.0
        )
        
        # Should handle errors gracefully
        assert isinstance(metrics, dict)
        assert metrics['domain'] == 'art'
    
    def test_enhancement_processing_time(self):
        """Test that processing time is accurately measured."""
        import time
        
        start_time = time.time()
        enhanced_bytes, metrics = self.enhancer.enhance_image(self.test_images['original'])
        actual_time = time.time() - start_time
        
        reported_time = metrics['processing_time']
        
        # Reported time should be reasonable compared to actual time
        assert reported_time > 0
        assert abs(reported_time - actual_time) < 1.0  # Within 1 second tolerance
    
    def test_scale_factor_calculation(self):
        """Test scale factor calculation."""
        enhanced_bytes, metrics = self.enhancer.enhance_image(self.test_images['original'])
        
        scale_factor = metrics.get('scale_factor', 1)
        assert scale_factor > 1  # Should upscale
        
        # Check if scale factor makes sense
        original_size = metrics.get('original_size', '64x64')
        enhanced_size = metrics.get('enhanced_size', '256x256')
        
        if 'x' in original_size and 'x' in enhanced_size:
            orig_width = int(original_size.split('x')[0])
            enh_width = int(enhanced_size.split('x')[0])
            expected_scale = enh_width / orig_width
            
            # Scale factor should be approximately correct
            assert abs(scale_factor - expected_scale) < 0.5
    
    def test_fallback_enhancement(self):
        """Test fallback enhancement when ESRGAN is not available."""
        # Force fallback by setting model to None
        original_model = self.enhancer.model
        self.enhancer.model = None
        
        try:
            enhanced_bytes, metrics = self.enhancer.enhance_image(self.test_images['original'])
            
            assert enhanced_bytes is not None
            assert metrics['model_used'] == 'Basic_Upscale'
            
        finally:
            # Restore original model
            self.enhancer.model = original_model


class TestMetricsIntegration:
    """Test integration between enhancement and metrics systems."""
    
    @classmethod
    def setup_class(cls):
        """Set up integration test fixtures."""
        cls.enhancer = ESRGANEnhancer()
        cls.metrics_agent = MetricsAgent()
    
    def test_end_to_end_metrics_pipeline(self):
        """Test complete metrics pipeline from enhancement to analysis."""
        # Create test image
        test_image = Image.new('RGB', (64, 64), color='blue')
        buffer = io.BytesIO()
        test_image.save(buffer, format='PNG')
        image_bytes = buffer.getvalue()
        
        # Enhance image
        enhanced_bytes, basic_metrics = self.enhancer.enhance_for_domain(image_bytes, 'art')
        
        # Convert to numpy for metrics
        original_np = np.array(Image.open(io.BytesIO(image_bytes)))
        enhanced_np = np.array(Image.open(io.BytesIO(enhanced_bytes)))
        
        # Calculate comprehensive metrics
        comprehensive_metrics = self.metrics_agent.calculate_enhancement_metrics(
            original_np, enhanced_np, 'art', basic_metrics['processing_time']
        )
        
        # Verify integration
        assert comprehensive_metrics['domain'] == 'art'
        assert 'overall_quality_score' in comprehensive_metrics
        assert 'quality_assessment' in comprehensive_metrics
        
        # Verify thresholds are applied
        thresholds = comprehensive_metrics['thresholds']
        assert thresholds['psnr_target'] == 28.0  # Art domain target
    
    def test_metrics_aggregation_compatibility(self):
        """Test that enhancement metrics integrate with aggregation system."""
        # Create dummy metrics for aggregation
        enhancement_metrics = {
            'domain': 'medical',
            'psnr': 38.5,
            'ssim': 0.96,
            'lpips': 0.03,
            'mse': 45.2,
            'processing_time': 2.1,
            'overall_quality_score': 0.92
        }
        
        detection_metrics = {'domain': 'medical', 'num_detections': 0, 'processing_time': 0.5}
        summary_metrics = {'domain': 'medical', 'word_count': 150, 'processing_time': 1.0}
        system_metrics = {'domain': 'medical', 'total_processing_time': 3.6}
        
        # Test aggregation
        aggregated = self.metrics_agent.aggregate_all_metrics(
            enhancement_metrics, detection_metrics, summary_metrics, system_metrics
        )
        
        assert 'aggregated_metrics' in aggregated
        assert 'overall_assessment' in aggregated
        assert aggregated['aggregated_metrics']['enhancement'] == enhancement_metrics


if __name__ == '__main__':
    pytest.main([__file__, '-v'])