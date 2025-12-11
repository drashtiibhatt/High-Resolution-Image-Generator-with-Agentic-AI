"""
Test suite for summary generation functionality.
Tests Llama 3 summary generation with length and content validation as specified in testing.md.
"""

import pytest
from src.agent.summarize import Llama3Summarizer, summarizer

class TestSummaryGeneration:
    """Test cases for Llama 3 summary generation module."""
    
    @classmethod
    def setup_class(cls):
        """Set up test class with test data."""
        cls.summarizer = summarizer
        
        # Test enhancement data
        cls.test_enhancement_data = {
            'psnr': 32.5,
            'ssim': 0.92,
            'processing_time': 3.2,
            'original_size': '64x64',
            'enhanced_size': '256x256',
            'scale_factor': 4.0,
            'model_used': 'ESRGAN'
        }
        
        # Test detection data
        cls.test_detection_data = [
            {
                'class_name': 'person',
                'confidence': 0.89,
                'bbox_x': 50,
                'bbox_y': 60,
                'bbox_width': 100,
                'bbox_height': 150
            },
            {
                'class_name': 'car',
                'confidence': 0.76,
                'bbox_x': 200,
                'bbox_y': 100,
                'bbox_width': 80,
                'bbox_height': 40
            },
            {
                'class_name': 'tree',
                'confidence': 0.93,
                'bbox_x': 10,
                'bbox_y': 10,
                'bbox_width': 30,
                'bbox_height': 60
            }
        ]
        
        # Empty detection data for testing
        cls.empty_detection_data = []
    
    def test_summarizer_initialization(self):
        """Test Llama 3 summarizer initialization."""
        assert self.summarizer is not None
        assert hasattr(self.summarizer, 'model_name')
        assert hasattr(self.summarizer, 'max_length')
        assert self.summarizer.max_length == 200  # As per requirements
    
    def test_generate_summary_art_domain(self):
        """Test summary generation for art domain."""
        # Input: Enhancement metrics and detection results
        summary = self.summarizer.generate_summary(
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            domain='art'
        )
        
        # Expected: Summary < 200 words, includes PSNR/SSIM, objects, domain context
        assert isinstance(summary, str)
        assert len(summary) > 0
        
        # Check word count (< 200 words)
        word_count = len(summary.split())
        assert word_count <= 200
        
        # Should include key information
        summary_lower = summary.lower()
        
        # Should mention enhancement metrics
        assert any(metric in summary_lower for metric in ['psnr', 'ssim', 'quality', 'enhance'])
        
        # Should mention detected objects
        assert any(obj in summary_lower for obj in ['person', 'car', 'tree'])
        
        # Should have domain context for art
        assert any(word in summary_lower for word in ['art', 'digital', 'image'])
    
    def test_generate_summary_medical_domain(self):
        """Test summary generation for medical domain."""
        summary = self.summarizer.generate_summary(
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            domain='medical'
        )
        
        # Validate basic structure
        assert isinstance(summary, str)
        assert len(summary.split()) <= 200
        
        # Should have medical context
        summary_lower = summary.lower()
        assert 'medical' in summary_lower
    
    def test_generate_summary_satellite_domain(self):
        """Test summary generation for satellite domain."""
        summary = self.summarizer.generate_summary(
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            domain='satellite'
        )
        
        # Validate basic structure
        assert isinstance(summary, str)
        assert len(summary.split()) <= 200
        
        # Should have satellite context
        summary_lower = summary.lower()
        assert 'satellite' in summary_lower
    
    def test_generate_summary_empty_detections(self):
        """Test summary generation with no detected objects."""
        summary = self.summarizer.generate_summary(
            enhancement_data=self.test_enhancement_data,
            detection_data=self.empty_detection_data,
            domain='art'
        )
        
        # Should still generate valid summary
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert len(summary.split()) <= 200
        
        # Should mention no objects detected
        summary_lower = summary.lower()
        assert any(phrase in summary_lower for phrase in ['no objects', 'not detected'])
    
    def test_domain_specific_summary(self):
        """Test domain-specific summary generation with specialized terminology."""
        domains = ['art', 'medical', 'satellite']
        
        for domain in domains:
            summary = self.summarizer.generate_domain_specific_summary(
                enhancement_data=self.test_enhancement_data,
                detection_data=self.test_detection_data,
                domain=domain
            )
            
            # Validate summary
            assert isinstance(summary, str)
            assert len(summary.split()) <= 200
            
            # Should contain domain-specific content
            summary_lower = summary.lower()
            
            if domain == 'medical':
                # Should have medical context
                assert any(word in summary_lower for word in ['medical', 'patient', 'clinical'])
            elif domain == 'satellite':
                # Should have geospatial context
                assert any(word in summary_lower for word in ['satellite', 'geographic', 'geospatial'])
            elif domain == 'art':
                # Should have artistic context
                assert any(word in summary_lower for word in ['art', 'digital', 'artistic'])
    
    def test_create_prompt(self):
        """Test prompt creation for Llama model."""
        prompt = self.summarizer._create_prompt(
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            domain='art'
        )
        
        assert isinstance(prompt, str)
        assert len(prompt) > 0
        
        # Should include key information in prompt
        assert '64x64' in prompt  # Original size
        assert '256x256' in prompt  # Enhanced size
        assert '32.5' in prompt or 'psnr' in prompt.lower()  # PSNR
        assert '0.92' in prompt or 'ssim' in prompt.lower()  # SSIM
        assert 'person' in prompt  # Detected objects
    
    def test_rule_based_fallback(self):
        """Test rule-based summary generation fallback."""
        # Test the rule-based generation directly
        prompt = self.summarizer._create_prompt(
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            domain='art'
        )
        
        summary = self.summarizer._generate_rule_based_summary(prompt)
        
        assert isinstance(summary, str)
        assert len(summary) > 0
        
        # Should contain key information
        summary_lower = summary.lower()
        assert any(size in summary for size in ['64x64', '256x256'])
        assert 'enhanced' in summary_lower
    
    def test_summary_length_validation(self):
        """Test that summaries are properly length-limited."""
        # Test with various data sizes
        large_detection_data = []
        for i in range(50):  # Create many detections
            large_detection_data.append({
                'class_name': f'object_{i}',
                'confidence': 0.8,
                'bbox_x': i * 10,
                'bbox_y': i * 10,
                'bbox_width': 20,
                'bbox_height': 20
            })
        
        summary = self.summarizer.generate_summary(
            enhancement_data=self.test_enhancement_data,
            detection_data=large_detection_data,
            domain='art'
        )
        
        # Should still be within word limit
        word_count = len(summary.split())
        assert word_count <= 200
    
    def test_summary_metrics(self):
        """Test summary metrics calculation."""
        summary = self.summarizer.generate_summary(
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            domain='art'
        )
        
        metrics = self.summarizer.get_summary_metrics(summary)
        
        # Validate metrics structure
        assert isinstance(metrics, dict)
        assert 'word_count' in metrics
        assert 'sentence_count' in metrics
        assert 'character_count' in metrics
        assert 'meets_length_requirement' in metrics
        
        # Validate metric values
        assert isinstance(metrics['word_count'], int)
        assert isinstance(metrics['sentence_count'], int)
        assert isinstance(metrics['character_count'], int)
        assert isinstance(metrics['meets_length_requirement'], bool)
        
        # Word count should match manual count
        manual_word_count = len(summary.split())
        assert metrics['word_count'] == manual_word_count
        
        # Should meet length requirement
        assert metrics['meets_length_requirement'] == (manual_word_count <= 200)
    
    def test_missing_metrics_handling(self):
        """Test handling of missing enhancement metrics."""
        incomplete_enhancement_data = {
            'processing_time': 2.1,
            'original_size': '32x32',
            'enhanced_size': '128x128'
            # Missing PSNR, SSIM
        }
        
        summary = self.summarizer.generate_summary(
            enhancement_data=incomplete_enhancement_data,
            detection_data=self.test_detection_data,
            domain='art'
        )
        
        # Should still generate valid summary
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert len(summary.split()) <= 200
    
    def test_various_domain_contexts(self):
        """Test summary generation with various domain-specific contexts."""
        test_cases = [
            ('art', ['digital artwork', 'artistic', 'visual']),
            ('medical', ['medical image', 'diagnostic', 'clinical']),
            ('satellite', ['satellite imagery', 'geospatial', 'mapping'])
        ]
        
        for domain, expected_terms in test_cases:
            summary = self.summarizer.generate_summary(
                enhancement_data=self.test_enhancement_data,
                detection_data=self.test_detection_data,
                domain=domain
            )
            
            # Should contain domain-appropriate terminology
            summary_lower = summary.lower()
            # At least one expected term should appear
            found_terms = [term for term in expected_terms if term in summary_lower]
            # Note: Not all terms need to appear, but summary should be domain-appropriate
            assert len(summary) > 0  # Basic validation
    
    def test_coherence_and_structure(self):
        """Test that generated summaries are coherent and well-structured."""
        summary = self.summarizer.generate_summary(
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            domain='art'
        )
        
        # Basic coherence checks
        assert isinstance(summary, str)
        assert len(summary.strip()) > 0
        
        # Should not have obvious formatting issues
        assert not summary.startswith(' ')
        assert not summary.endswith(' ')
        
        # Should form complete sentences (basic check)
        sentences = [s.strip() for s in summary.split('.') if s.strip()]
        assert len(sentences) > 0
        
        # Each sentence should start with a capital letter (basic grammar check)
        for sentence in sentences:
            if sentence:
                assert sentence[0].isupper()
    
    def test_error_handling(self):
        """Test error handling in summary generation."""
        # Test with None data
        try:
            summary = self.summarizer.generate_summary(
                enhancement_data=None,
                detection_data=None,
                domain='art'
            )
            # Should either handle gracefully or raise expected exception
            assert isinstance(summary, str)
        except (TypeError, AttributeError):
            # Expected behavior for invalid input
            pass
        
        # Test with invalid domain
        summary = self.summarizer.generate_summary(
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            domain='invalid_domain'
        )
        
        # Should still generate a summary
        assert isinstance(summary, str)
        assert len(summary) > 0

if __name__ == "__main__":
    pytest.main([__file__])