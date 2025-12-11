"""
Test suite for query answering functionality.
Tests LangChain query answering with context awareness as specified in testing.md.
"""

import pytest
from src.agent.query import QueryAnsweringAgent, query_agent

class TestQueryAnswering:
    """Test cases for LangChain query answering module."""
    
    @classmethod
    def setup_class(cls):
        """Set up test class with test data."""
        cls.query_agent = query_agent
        
        # Test context data
        cls.test_image_id = 1
        cls.test_enhancement_data = {
            'psnr': 35.2,
            'ssim': 0.94,
            'processing_time': 2.8,
            'original_size': '128x128',
            'enhanced_size': '512x512',
            'scale_factor': 4.0,
            'model_used': 'ESRGAN'
        }
        
        cls.test_detection_data = [
            {
                'class_name': 'person',
                'confidence': 0.92,
                'bbox_x': 100,
                'bbox_y': 50,
                'bbox_width': 80,
                'bbox_height': 150
            },
            {
                'class_name': 'car',
                'confidence': 0.85,
                'bbox_x': 300,
                'bbox_y': 200,
                'bbox_width': 120,
                'bbox_height': 60
            }
        ]
        
        cls.test_summary = "Successfully enhanced digital artwork from 128x128 to 512x512 in 2.8 seconds. Quality metrics show PSNR = 35.2, SSIM = 0.94, indicating excellent enhancement results. Object detection identified 1 person and 1 car in the enhanced image. The enhanced digital artwork shows improved clarity and visual appeal."
    
    def test_query_agent_initialization(self):
        """Test query answering agent initialization."""
        assert self.query_agent is not None
        assert hasattr(self.query_agent, 'llm')
        assert hasattr(self.query_agent, 'memory')
        assert hasattr(self.query_agent, 'conversation')
        assert hasattr(self.query_agent, 'current_context')
    
    def test_set_context(self):
        """Test setting context for query answering."""
        # Set context
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        # Verify context is set
        context = self.query_agent.current_context
        assert context['image_id'] == self.test_image_id
        assert context['enhancement_data'] == self.test_enhancement_data
        assert context['detection_data'] == self.test_detection_data
        assert context['summary'] == self.test_summary
        assert 'timestamp' in context
    
    def test_psnr_query(self):
        """Test queries about PSNR values."""
        # Set context first
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        # Query variants for PSNR
        psnr_queries = [
            "What is the PSNR?",
            "What is the PSNR value?", 
            "Tell me the PSNR of this image",
            "Show PSNR"
        ]
        
        for query in psnr_queries:
            response = self.query_agent.answer_query(query)
            
            # Expected: Accurate, context-aware responses
            assert isinstance(response, str)
            assert len(response) > 0
            
            # Should contain PSNR information
            response_lower = response.lower()
            assert 'psnr' in response_lower
            assert '35.2' in response  # Specific PSNR value
    
    def test_ssim_query(self):
        """Test queries about SSIM values."""
        # Set context
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        response = self.query_agent.answer_query("What is the SSIM value?")
        
        assert isinstance(response, str)
        assert len(response) > 0
        
        # Should contain SSIM information
        response_lower = response.lower()
        assert 'ssim' in response_lower
        assert '0.94' in response  # Specific SSIM value
    
    def test_object_detection_queries(self):
        """Test queries about detected objects."""
        # Set context
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        object_queries = [
            "What objects were detected?",
            "List detected objects",
            "What did you find in the image?",
            "What objects are in the image?"
        ]
        
        for query in object_queries:
            response = self.query_agent.answer_query(query)
            
            assert isinstance(response, str)
            assert len(response) > 0
            
            # Should mention detected objects
            response_lower = response.lower()
            assert any(obj in response_lower for obj in ['person', 'car'])
            
            # Should include confidence information
            assert any(conf in response for conf in ['0.92', '0.85'])
    
    def test_enhancement_process_queries(self):
        """Test queries about the enhancement process."""
        # Set context
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        enhancement_queries = [
            "How was the image enhanced?",
            "What enhancement was used?",
            "Tell me about the enhancement process",
            "How did you improve the image?"
        ]
        
        for query in enhancement_queries:
            response = self.query_agent.answer_query(query)
            
            assert isinstance(response, str)
            assert len(response) > 0
            
            # Should mention enhancement details
            response_lower = response.lower()
            assert any(term in response_lower for term in ['enhanced', 'esrgan', 'improve'])
            
            # Should include size information
            assert any(size in response for size in ['128x128', '512x512'])
    
    def test_size_dimension_queries(self):
        """Test queries about image sizes and dimensions."""
        # Set context
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        size_queries = [
            "What is the image size?",
            "What are the dimensions?",
            "Original vs enhanced size?",
            "How big is the image?"
        ]
        
        for query in size_queries:
            response = self.query_agent.answer_query(query)
            
            assert isinstance(response, str)
            assert len(response) > 0
            
            # Should include size information
            assert '128x128' in response  # Original size
            assert '512x512' in response  # Enhanced size
    
    def test_processing_time_queries(self):
        """Test queries about processing time."""
        # Set context
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        time_queries = [
            "How long did it take?",
            "What was the processing time?",
            "How fast was the enhancement?",
            "Processing duration?"
        ]
        
        for query in time_queries:
            response = self.query_agent.answer_query(query)
            
            assert isinstance(response, str)
            assert len(response) > 0
            
            # Should mention processing time
            assert '2.8' in response or '2.80' in response
            response_lower = response.lower()
            assert 'second' in response_lower
    
    def test_summary_queries(self):
        """Test queries requesting summaries."""
        # Set context
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        summary_queries = [
            "Give me a summary",
            "What happened?",
            "Summarize the results",
            "Overview please"
        ]
        
        for query in summary_queries:
            response = self.query_agent.answer_query(query)
            
            assert isinstance(response, str)
            assert len(response) > 0
            
            # Should contain summary information
            # Either the full summary or key points from it
            response_lower = response.lower()
            assert any(term in response_lower for term in ['enhanced', 'detected', 'image'])
    
    def test_confidence_queries(self):
        """Test queries about detection confidence."""
        # Set context
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        response = self.query_agent.answer_query("What was the confidence of detected objects?")
        
        assert isinstance(response, str)
        assert len(response) > 0
        
        # Should include confidence statistics
        response_lower = response.lower()
        assert 'confidence' in response_lower
        assert any(conf in response for conf in ['0.92', '0.85'])
    
    def test_context_awareness(self):
        """Test that queries are answered with proper context awareness."""
        # Set context
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        # Ask multiple related queries
        response1 = self.query_agent.answer_query("What is the PSNR?")
        response2 = self.query_agent.answer_query("What objects were detected?")
        response3 = self.query_agent.answer_query("How long did processing take?")
        
        # All responses should be contextually appropriate
        assert '35.2' in response1
        assert any(obj in response2.lower() for obj in ['person', 'car'])
        assert '2.8' in response3
    
    def test_fallback_responses(self):
        """Test fallback responses for unrecognized queries."""
        # Set context
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        # Ask unrelated question
        response = self.query_agent.answer_query("What is the weather today?")
        
        assert isinstance(response, str)
        assert len(response) > 0
        
        # Should provide helpful fallback
        response_lower = response.lower()
        assert any(term in response_lower for term in ['help', 'image', 'enhancement', 'detection'])
    
    def test_query_without_context(self):
        """Test query answering without set context."""
        # Clear any existing context
        self.query_agent.clear_context()
        
        response = self.query_agent.answer_query("What is the PSNR?")
        
        assert isinstance(response, str)
        assert len(response) > 0
        
        # Should indicate no context or provide general information
        response_lower = response.lower()
        assert any(term in response_lower for term in ['not available', 'psnr', 'help'])
    
    def test_available_queries(self):
        """Test getting list of available query examples."""
        examples = self.query_agent.get_available_queries()
        
        assert isinstance(examples, list)
        assert len(examples) > 0
        
        # Should contain various query types
        examples_text = ' '.join(examples).lower()
        assert 'psnr' in examples_text
        assert 'object' in examples_text or 'detect' in examples_text
        assert 'summary' in examples_text
    
    def test_clear_context(self):
        """Test context clearing functionality."""
        # Set context first
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        # Verify context is set
        assert self.query_agent.current_context != {}
        
        # Clear context
        self.query_agent.clear_context()
        
        # Verify context is cleared
        assert self.query_agent.current_context == {}
    
    def test_empty_detection_queries(self):
        """Test queries when no objects were detected."""
        # Set context with empty detections
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=[],  # Empty detection list
            summary="Image enhanced but no objects detected."
        )
        
        response = self.query_agent.answer_query("What objects were detected?")
        
        assert isinstance(response, str)
        assert len(response) > 0
        
        # Should indicate no objects detected
        response_lower = response.lower()
        assert any(phrase in response_lower for phrase in ['no objects', 'not detected', 'no detection'])
    
    def test_missing_metrics_queries(self):
        """Test queries when metrics are missing."""
        # Set context with missing metrics
        incomplete_data = {
            'processing_time': 1.5,
            'original_size': '64x64',
            'enhanced_size': '256x256'
            # Missing PSNR, SSIM
        }
        
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=incomplete_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        response = self.query_agent.answer_query("What is the PSNR?")
        
        assert isinstance(response, str)
        assert len(response) > 0
        
        # Should indicate metric is not available
        response_lower = response.lower()
        assert any(phrase in response_lower for phrase in ['not available', 'psnr'])
    
    def test_response_consistency(self):
        """Test that similar queries get consistent responses."""
        # Set context
        self.query_agent.set_context(
            image_id=self.test_image_id,
            enhancement_data=self.test_enhancement_data,
            detection_data=self.test_detection_data,
            summary=self.test_summary
        )
        
        # Ask same question multiple times
        response1 = self.query_agent.answer_query("What is the PSNR?")
        response2 = self.query_agent.answer_query("What is the PSNR?")
        
        # Responses should contain same key information
        assert '35.2' in response1
        assert '35.2' in response2
        # Both should mention PSNR
        assert 'PSNR' in response1 or 'psnr' in response1.lower()
        assert 'PSNR' in response2 or 'psnr' in response2.lower()

if __name__ == "__main__":
    pytest.main([__file__])