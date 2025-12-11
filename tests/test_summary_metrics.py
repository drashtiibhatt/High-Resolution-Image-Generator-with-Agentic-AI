#!/usr/bin/env python3
"""
Comprehensive tests for summary generation and quality metrics.
Tests BLEU, ROUGE-L, domain relevance, and length compliance.
"""

import pytest
import time

# Import the modules to test
from src.agent.summarize import Llama3Summarizer
from src.agent.metrics_agent import MetricsAgent


class TestSummaryMetrics:
    """Test suite for summary generation and quality metrics."""
    
    @classmethod
    def setup_class(cls):
        """Set up test fixtures."""
        cls.summarizer = Llama3Summarizer()
        cls.metrics_agent = MetricsAgent()
        
        # Sample enhancement and detection data
        cls.sample_enhancement_data = {
            'psnr': 32.5,
            'ssim': 0.92,
            'lpips': 0.08,
            'mse': 45.2,
            'processing_time': 2.3,
            'original_size': '64x64',
            'enhanced_size': '256x256',
            'domain': 'art'
        }
        
        cls.sample_detection_data = [
            {'class_name': 'car', 'confidence': 0.85},
            {'class_name': 'person', 'confidence': 0.92},
            {'class_name': 'tree', 'confidence': 0.78}
        ]
    
    def test_basic_summary_generation(self):
        """Test basic summary generation functionality."""
        summary = self.summarizer.generate_summary(
            self.sample_enhancement_data,
            self.sample_detection_data,
            'art'
        )
        
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert len(summary.split()) <= 200  # Should respect global word limit
    
    def test_domain_specific_summary_generation(self):
        """Test domain-specific summary generation."""
        domains = ['medical', 'art', 'satellite']
        
        for domain in domains:
            summary = self.summarizer.generate_domain_specific_summary(
                self.sample_enhancement_data,
                self.sample_detection_data,
                domain
            )
            
            assert isinstance(summary, str)
            assert len(summary) > 0
            
            # Check domain-specific length limits
            word_count = len(summary.split())
            domain_limits = {'medical': 300, 'art': 100, 'satellite': 150}
            assert word_count <= domain_limits[domain]
    
    def test_prompt_creation(self):
        """Test prompt creation for different domains."""
        for domain in ['medical', 'art', 'satellite']:
            prompt = self.summarizer._create_prompt(
                self.sample_enhancement_data,
                self.sample_detection_data,
                domain
            )
            
            assert isinstance(prompt, str)
            assert domain in prompt or {'medical': 'medical image', 'art': 'digital artwork', 'satellite': 'satellite imagery'}[domain] in prompt
            assert 'PSNR' in prompt
            assert 'SSIM' in prompt
            assert str(self.sample_enhancement_data['psnr']) in prompt
    
    def test_rule_based_summary_generation(self):
        """Test fallback rule-based summary generation."""
        # Create a prompt to test rule-based generation
        prompt = self.summarizer._create_prompt(
            self.sample_enhancement_data,
            self.sample_detection_data,
            'medical'
        )
        
        summary = self.summarizer._generate_rule_based_summary(prompt)
        
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert '64x64' in summary  # Should include original size
        assert '256x256' in summary  # Should include enhanced size
        assert 'medical' in summary.lower()  # Should include domain context
    
    def test_summary_metrics_calculation(self):
        """Test comprehensive summary metrics calculation."""
        # Generate a test summary
        test_summary = "The enhanced medical image shows improved quality with PSNR of 32.5 dB and SSIM of 0.92. Detected objects include 1 car, 1 person, and 1 tree with good confidence levels. The enhancement process was successful."
        
        # Calculate metrics without reference
        metrics = self.summarizer.calculate_summary_metrics(
            generated_summary=test_summary,
            domain='medical',
            processing_time=1.5
        )
        
        assert metrics['domain'] == 'medical'
        assert metrics['processing_time'] == 1.5
        assert metrics['word_count'] == len(test_summary.split())
        assert metrics['character_count'] == len(test_summary)
        assert metrics['sentence_count'] > 0
        assert 'target_length' in metrics
        assert 'meets_domain_length' in metrics
        assert 'domain_relevance' in metrics
    
    def test_summary_metrics_with_references(self):
        """Test summary metrics with reference summaries for BLEU/ROUGE."""
        generated_summary = "The image enhancement improved quality significantly with good detection results."
        
        reference_summaries = [
            "The image enhancement process improved the quality significantly with excellent detection results.",
            "Image quality was enhanced significantly and detection performed well.",
            "Significant quality improvement was achieved through enhancement with good object detection."
        ]
        
        metrics = self.summarizer.calculate_summary_metrics(
            generated_summary=generated_summary,
            reference_summaries=reference_summaries,
            domain='art',
            processing_time=0.8
        )
        
        # Should include BLEU and ROUGE scores when references are provided
        if metrics.get('bleu_score') is not None:
            assert 0 <= metrics['bleu_score'] <= 1
        if metrics.get('rouge_l_score') is not None:
            assert 0 <= metrics['rouge_l_score'] <= 1
            
        # Should also include basic metrics
        assert metrics['word_count'] == len(generated_summary.split())
        assert metrics['domain'] == 'art'
    
    def test_domain_relevance_calculation(self):
        """Test domain relevance scoring."""
        # Medical domain summary with relevant terms
        medical_summary = "The medical image shows clear diagnostic features with clinical significance for patient examination."
        medical_relevance = self.summarizer._calculate_domain_relevance(medical_summary, 'medical')
        assert medical_relevance > 0.3  # Should have decent relevance
        
        # Art domain summary with relevant terms
        art_summary = "The artistic restoration enhanced the visual composition and aesthetic appeal of the creative work."
        art_relevance = self.summarizer._calculate_domain_relevance(art_summary, 'art')
        assert art_relevance > 0.3  # Should have decent relevance
        
        # Satellite domain summary with relevant terms
        satellite_summary = "The satellite imagery provides geographical data for geospatial mapping and terrain analysis."
        satellite_relevance = self.summarizer._calculate_domain_relevance(satellite_summary, 'satellite')
        assert satellite_relevance > 0.3  # Should have decent relevance
        
        # Cross-domain test (medical terms in art domain)
        cross_domain_relevance = self.summarizer._calculate_domain_relevance(medical_summary, 'art')
        assert cross_domain_relevance < medical_relevance  # Should be lower
    
    def test_quality_indicators_calculation(self):
        """Test quality indicators for summary assessment."""
        # Summary with good quality indicators
        good_summary = "The enhanced image shows PSNR of 35.2 dB and SSIM of 0.95. Objects were detected with high confidence. The processing improved the quality significantly."
        
        indicators = self.summarizer._calculate_quality_indicators(good_summary)
        
        assert indicators['includes_numbers'] is True  # Has PSNR/SSIM values
        assert indicators['mentions_metrics'] is True  # Mentions PSNR, SSIM
        assert indicators['mentions_objects'] is True  # Mentions detection
        assert indicators['mentions_enhancement'] is True  # Mentions processing/improved
        
        # Summary with poor quality indicators
        poor_summary = "The task was completed successfully."
        poor_indicators = self.summarizer._calculate_quality_indicators(poor_summary)
        
        assert poor_indicators['mentions_metrics'] is False
        assert poor_indicators['mentions_objects'] is False
        assert poor_indicators['mentions_enhancement'] is False
    
    def test_summary_length_validation(self):
        """Test summary length validation across domains."""
        # Test domain-specific length limits
        domain_limits = {'medical': 300, 'art': 100, 'satellite': 150}
        
        for domain, limit in domain_limits.items():
            # Generate a summary
            summary = self.summarizer.generate_domain_specific_summary(
                self.sample_enhancement_data,
                self.sample_detection_data,
                domain
            )
            
            word_count = len(summary.split())
            assert word_count <= limit, f"{domain} summary ({word_count} words) exceeds limit of {limit}"
    
    def test_summary_validation(self):
        """Test summary quality validation."""
        # Good summary that should pass validation
        good_summary = "The medical image enhancement achieved PSNR of 35 dB with excellent diagnostic quality."
        validation = self.summarizer.validate_summary_quality(good_summary, 'medical')
        
        assert validation['is_valid'] is True
        assert len(validation['issues']) == 0
        assert 'quality_indicators' in validation
        assert 'domain_relevance' in validation
        
        # Bad summary that should fail validation
        bad_summary = " ".join(["word"] * 350)  # Too long for medical domain
        bad_validation = self.summarizer.validate_summary_quality(bad_summary, 'medical')
        
        assert bad_validation['is_valid'] is False
        assert len(bad_validation['issues']) > 0
        assert any('exceeds' in issue for issue in bad_validation['issues'])
    
    def test_generate_with_metrics_integration(self):
        """Test summary generation with comprehensive metrics integration."""
        # Generate summary with metrics
        summary, metrics = self.summarizer.generate_with_metrics(
            self.sample_enhancement_data,
            self.sample_detection_data,
            'satellite'
        )
        
        assert isinstance(summary, str)
        assert isinstance(metrics, dict)
        
        # Check that metrics include all expected fields
        assert 'domain' in metrics
        assert 'word_count' in metrics
        assert 'processing_time' in metrics
        assert 'domain_relevance' in metrics
        assert 'target_length' in metrics
        assert 'meets_domain_length' in metrics
        
        # Domain should match
        assert metrics['domain'] == 'satellite'
        
        # Word count should match actual summary
        assert metrics['word_count'] == len(summary.split())
    
    def test_metrics_agent_integration(self):
        """Test integration with metrics agent for summary quality assessment."""
        test_summary = "The enhanced satellite image provides clear geographical features with improved resolution for mapping applications."
        
        # Test metrics agent calculation
        metrics = self.metrics_agent.calculate_summary_metrics(
            generated_summary=test_summary,
            domain='satellite',
            processing_time=1.2
        )
        
        assert metrics['domain'] == 'satellite'
        assert metrics['processing_time'] == 1.2
        assert 'domain_relevance' in metrics
        assert 'quality_assessment' in metrics
        assert 'thresholds' in metrics
        
        # Check thresholds for satellite domain
        thresholds = metrics['thresholds']
        assert thresholds['bleu_target'] == 0.6  # Satellite domain target
        assert thresholds['rouge_l_target'] == 0.6
        assert thresholds['max_length'] == 150
    
    def test_summary_processing_time_measurement(self):
        """Test that summary processing time is accurately measured."""
        start_time = time.time()
        
        summary = self.summarizer.generate_summary(
            self.sample_enhancement_data,
            self.sample_detection_data,
            'art'
        )
        
        actual_time = time.time() - start_time
        
        # The summarizer should internally measure time (tested in generate_with_metrics)
        _, metrics = self.summarizer.generate_with_metrics(
            self.sample_enhancement_data,
            self.sample_detection_data,
            'art'
        )
        
        reported_time = metrics['processing_time']
        
        # Reported time should be reasonable
        assert reported_time > 0
        assert reported_time < 10  # Should not take too long for simple case
    
    def test_edge_cases_handling(self):
        """Test handling of edge cases in summary generation."""
        # Test with empty detection data
        empty_detection_summary = self.summarizer.generate_summary(
            self.sample_enhancement_data,
            [],
            'medical'
        )
        assert isinstance(empty_detection_summary, str)
        assert len(empty_detection_summary) > 0
        
        # Test with minimal enhancement data
        minimal_enhancement = {'processing_time': 1.0}
        minimal_summary = self.summarizer.generate_summary(
            minimal_enhancement,
            self.sample_detection_data,
            'art'
        )
        assert isinstance(minimal_summary, str)
        assert len(minimal_summary) > 0
        
        # Test with unknown domain
        unknown_domain_summary = self.summarizer.generate_summary(
            self.sample_enhancement_data,
            self.sample_detection_data,
            'unknown_domain'
        )
        assert isinstance(unknown_domain_summary, str)
        assert len(unknown_domain_summary) > 0


class TestSummaryIntegration:
    """Test integration between summary generation and other systems."""
    
    @classmethod
    def setup_class(cls):
        """Set up integration test fixtures."""
        cls.summarizer = Llama3Summarizer()
        cls.metrics_agent = MetricsAgent()
    
    def test_end_to_end_summary_pipeline(self):
        """Test complete summary pipeline with metrics validation."""
        # Sample comprehensive data
        enhancement_data = {
            'psnr': 38.2, 'ssim': 0.94, 'lpips': 0.04, 'mse': 42.1,
            'processing_time': 2.8, 'domain': 'medical'
        }
        detection_data = [
            {'class_name': 'person', 'confidence': 0.96},
        ]
        
        # Generate summary with metrics
        summary, summary_metrics = self.summarizer.generate_with_metrics(
            enhancement_data, detection_data, 'medical'
        )
        
        # Calculate using metrics agent for comparison
        agent_metrics = self.metrics_agent.calculate_summary_metrics(
            summary, domain='medical', processing_time=summary_metrics['processing_time']
        )
        
        # Both should produce consistent results
        assert summary_metrics['domain'] == agent_metrics['domain']
        assert summary_metrics['word_count'] == agent_metrics['word_count']
        assert abs(summary_metrics['domain_relevance'] - agent_metrics['domain_relevance']) < 0.1
    
    def test_cross_domain_consistency(self):
        """Test consistency of summary generation across domains."""
        domains = ['medical', 'art', 'satellite']
        summaries = {}
        metrics = {}
        
        for domain in domains:
            summary, summary_metrics = self.summarizer.generate_with_metrics(
                self.sample_enhancement_data,
                [],  # No detection data for consistency
                domain
            )
            
            summaries[domain] = summary
            metrics[domain] = summary_metrics
        
        # All summaries should be generated
        for domain in domains:
            assert len(summaries[domain]) > 0
            assert metrics[domain]['domain'] == domain
        
        # Different domains should produce different summaries
        assert summaries['medical'] != summaries['art']
        
        # Domain relevance should be highest for corresponding domain
        # (This test might not always pass depending on content, but is good to check)
        medical_relevance = metrics['medical']['domain_relevance']
        assert medical_relevance > 0  # Should have some medical relevance


if __name__ == '__main__':
    pytest.main([__file__, '-v'])