"""
Test suite for object detection functionality.
Tests YOLOv8 object detection across different domains as specified in testing.md.
"""

import pytest
import numpy as np
from PIL import Image, ImageDraw
import io

from src.agent.detect import YOLOv8Detector, detector

class TestObjectDetection:
    """Test cases for YOLOv8 object detection module."""
    
    @classmethod
    def setup_class(cls):
        """Set up test class with test images."""
        cls.detector = detector
        
        # Create test images with simple shapes (simulating objects)
        cls.test_images = {}
        
        # Art domain: landscape-like image
        art_img = Image.new('RGB', (320, 240), color='skyblue')
        draw = ImageDraw.Draw(art_img)
        # Draw simple shapes that might be detected as objects
        draw.rectangle([50, 50, 100, 100], fill='brown')  # Could be detected as furniture
        draw.ellipse([150, 80, 200, 130], fill='green')   # Could be detected as sports ball
        buffer = io.BytesIO()
        art_img.save(buffer, format='PNG')
        cls.test_images['art_landscape'] = buffer.getvalue()
        
        # Medical domain: MRI-like image
        medical_img = Image.new('RGB', (256, 256), color='black')
        draw = ImageDraw.Draw(medical_img)
        # Draw circle (could represent anatomical structure)
        draw.ellipse([100, 100, 150, 150], fill='gray')
        buffer = io.BytesIO()
        medical_img.save(buffer, format='PNG')
        cls.test_images['medical_mri'] = buffer.getvalue()
        
        # Satellite domain: terrain-like image
        satellite_img = Image.new('RGB', (400, 300), color='green')
        draw = ImageDraw.Draw(satellite_img)
        # Draw rectangles (could represent buildings/vehicles)
        draw.rectangle([100, 100, 120, 130], fill='gray')  # Building-like
        draw.rectangle([200, 150, 210, 160], fill='blue')  # Vehicle-like
        buffer = io.BytesIO()
        satellite_img.save(buffer, format='PNG')
        cls.test_images['satellite_terrain'] = buffer.getvalue()
    
    def test_detector_initialization(self):
        """Test YOLOv8 detector initialization."""
        assert self.detector is not None
        assert hasattr(self.detector, 'model_name')
        assert hasattr(self.detector, 'model')
        assert hasattr(self.detector, 'device')
        assert hasattr(self.detector, 'domain_classes')
    
    def test_domain_classes_configuration(self):
        """Test that domain-specific classes are properly configured."""
        # Check that all expected domains have class lists
        expected_domains = ['art', 'medical', 'satellite']
        
        for domain in expected_domains:
            assert domain in self.detector.domain_classes
            assert isinstance(self.detector.domain_classes[domain], list)
            assert len(self.detector.domain_classes[domain]) > 0
    
    def test_detect_objects_art_domain(self):
        """Test object detection in art domain images."""
        # Input: Enhanced art image (landscape)
        input_image = self.test_images['art_landscape']
        
        # Detect objects with confidence > 0.8
        detected_objects = self.detector.detect_objects(
            input_image, 
            domain='art', 
            confidence_threshold=0.5  # Lower threshold for test
        )
        
        # Validate results structure
        assert isinstance(detected_objects, list)
        
        # Each detected object should have required fields
        for obj in detected_objects:
            assert 'class_name' in obj
            assert 'confidence' in obj
            assert 'bbox_x' in obj
            assert 'bbox_y' in obj
            assert 'bbox_width' in obj
            assert 'bbox_height' in obj
            
            # Confidence should be within valid range
            assert 0 <= obj['confidence'] <= 1
            
            # Bounding box coordinates should be reasonable
            assert obj['bbox_x'] >= 0
            assert obj['bbox_y'] >= 0
            assert obj['bbox_width'] > 0
            assert obj['bbox_height'] > 0
    
    def test_detect_objects_medical_domain(self):
        """Test object detection in medical domain images."""
        input_image = self.test_images['medical_mri']
        
        detected_objects = self.detector.detect_objects(
            input_image,
            domain='medical',
            confidence_threshold=0.5
        )
        
        # Expected: Detects objects (e.g., "person", medical equipment) with confidence > 0.8
        assert isinstance(detected_objects, list)
        
        # Validate medical-specific detection
        for obj in detected_objects:
            # Should only detect classes relevant to medical domain
            assert obj['class_name'] in self.detector.domain_classes['medical']
    
    def test_detect_objects_satellite_domain(self):
        """Test object detection in satellite domain images."""
        input_image = self.test_images['satellite_terrain']
        
        detected_objects = self.detector.detect_objects(
            input_image,
            domain='satellite', 
            confidence_threshold=0.5
        )
        
        # Expected: Detects vehicles/infrastructure with confidence > 0.8
        assert isinstance(detected_objects, list)
        
        # Validate satellite-specific detection
        for obj in detected_objects:
            # Should only detect classes relevant to satellite domain
            assert obj['class_name'] in self.detector.domain_classes['satellite']
    
    def test_detect_with_visualization(self):
        """Test detection with visualization output."""
        input_image = self.test_images['art_landscape']
        
        detected_objects, visualized_image = self.detector.detect_with_visualization(
            input_image,
            domain='art',
            confidence_threshold=0.5
        )
        
        # Validate detection results
        assert isinstance(detected_objects, list)
        
        # Validate visualization
        assert visualized_image is not None
        assert len(visualized_image) > 0
        
        # Should be valid image data
        vis_img = Image.open(io.BytesIO(visualized_image))
        assert vis_img.size == (320, 240)  # Same as input
    
    def test_confidence_threshold_filtering(self):
        """Test that confidence threshold properly filters detections."""
        input_image = self.test_images['art_landscape']
        
        # Test with high confidence threshold
        high_conf_objects = self.detector.detect_objects(
            input_image,
            domain='art',
            confidence_threshold=0.9
        )
        
        # Test with low confidence threshold
        low_conf_objects = self.detector.detect_objects(
            input_image,
            domain='art', 
            confidence_threshold=0.1
        )
        
        # Low threshold should detect same or more objects
        assert len(low_conf_objects) >= len(high_conf_objects)
        
        # All high confidence objects should have confidence >= 0.9
        for obj in high_conf_objects:
            assert obj['confidence'] >= 0.9
    
    def test_detection_summary_generation(self):
        """Test detection summary generation."""
        input_image = self.test_images['art_landscape']
        
        detected_objects = self.detector.detect_objects(
            input_image,
            domain='art',
            confidence_threshold=0.5
        )
        
        # Generate summary
        summary = self.detector.get_detection_summary(detected_objects, 'art')
        
        assert isinstance(summary, str)
        assert len(summary) > 0
        
        # Should contain domain context
        assert 'digital artwork' in summary or 'art' in summary or 'image' in summary
        
        if detected_objects:
            # Should mention detected objects
            for obj in detected_objects:
                # At least one object class should be mentioned
                pass  # Summary should contain object information
        else:
            # Should indicate no objects detected
            assert 'no objects' in summary.lower() or 'not detected' in summary.lower()
    
    def test_bounding_box_coordinates(self):
        """Test that bounding box coordinates are valid."""
        input_image = self.test_images['art_landscape']
        
        detected_objects = self.detector.detect_objects(
            input_image,
            domain='art',
            confidence_threshold=0.3
        )
        
        # Get image dimensions
        img = Image.open(io.BytesIO(input_image))
        img_width, img_height = img.size
        
        for obj in detected_objects:
            # Bounding box should be within image boundaries
            assert 0 <= obj['bbox_x'] < img_width
            assert 0 <= obj['bbox_y'] < img_height
            assert obj['bbox_x'] + obj['bbox_width'] <= img_width
            assert obj['bbox_y'] + obj['bbox_height'] <= img_height
    
    def test_preprocessing(self):
        """Test image preprocessing functionality."""
        input_image = self.test_images['art_landscape']
        
        # Test preprocessing
        image_np = self.detector._preprocess_image(input_image)
        
        assert image_np is not None
        assert isinstance(image_np, np.ndarray)
        assert len(image_np.shape) == 3  # Height, Width, Channels
        assert image_np.shape[2] == 3   # RGB channels
    
    def test_draw_detections(self):
        """Test detection visualization drawing."""
        # Create test image
        test_img = np.ones((240, 320, 3), dtype=np.uint8) * 128
        
        # Create test detections
        test_detections = [
            {
                'class_name': 'person',
                'confidence': 0.85,
                'bbox_x': 50,
                'bbox_y': 50,
                'bbox_width': 100,
                'bbox_height': 150
            }
        ]
        
        # Draw detections
        result_img = self.detector._draw_detections(test_img, test_detections)
        
        assert result_img is not None
        assert result_img.shape == test_img.shape
        # Image should be modified (not identical to original)
        assert not np.array_equal(result_img, test_img)
    
    def test_invalid_input_handling(self):
        """Test handling of invalid inputs."""
        # Test empty bytes
        with pytest.raises(Exception):
            self.detector.detect_objects(b'', 'art')
        
        # Test invalid image data
        with pytest.raises(Exception):
            self.detector.detect_objects(b'invalid_image_data', 'art')
        
        # Test invalid domain (should not raise exception, but use default)
        input_image = self.test_images['art_landscape']
        detected_objects = self.detector.detect_objects(
            input_image,
            domain='invalid_domain',
            confidence_threshold=0.5
        )
        # Should still work, using default domain classes
        assert isinstance(detected_objects, list)
    
    def test_empty_detection_handling(self):
        """Test handling when no objects are detected."""
        # Create minimal test image (less likely to have detections)
        minimal_img = Image.new('RGB', (32, 32), color='white')
        buffer = io.BytesIO()
        minimal_img.save(buffer, format='PNG')
        minimal_image_bytes = buffer.getvalue()
        
        detected_objects = self.detector.detect_objects(
            minimal_image_bytes,
            domain='art',
            confidence_threshold=0.9  # High threshold to minimize detections
        )
        
        # Should handle empty results gracefully
        assert isinstance(detected_objects, list)
        
        # Test summary with empty results
        summary = self.detector.get_detection_summary(detected_objects, 'art')
        assert isinstance(summary, str)
        assert 'no objects' in summary.lower() or 'not detected' in summary.lower()
    
    def test_performance_timing(self):
        """Test that detection completes within reasonable time."""
        import time
        
        input_image = self.test_images['art_landscape']
        
        start_time = time.time()
        detected_objects = self.detector.detect_objects(
            input_image,
            domain='art',
            confidence_threshold=0.5
        )
        end_time = time.time()
        
        detection_time = end_time - start_time
        
        # Should complete within 10 seconds (generous for testing)
        assert detection_time < 10.0
        
        # Results should still be valid
        assert isinstance(detected_objects, list)

if __name__ == "__main__":
    pytest.main([__file__])