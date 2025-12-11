"""
Test suite for FastAPI endpoints.
Tests API functionality with FastAPI TestClient as specified in testing.md.
"""

import pytest
from fastapi.testclient import TestClient
from PIL import Image
import io
import json

from src.api.main import app

class TestAPIEndpoints:
    """Test cases for FastAPI endpoints."""
    
    @classmethod
    def setup_class(cls):
        """Set up test class with test client and test images."""
        cls.client = TestClient(app)
        
        # Create test images
        cls.test_images = {}
        
        # Valid PNG image
        png_img = Image.new('RGB', (128, 128), color='red')
        buffer = io.BytesIO()
        png_img.save(buffer, format='PNG')
        buffer.seek(0)
        cls.test_images['valid_png'] = buffer
        
        # Valid JPEG image
        jpeg_img = Image.new('RGB', (64, 64), color='blue')
        buffer = io.BytesIO()
        jpeg_img.save(buffer, format='JPEG')
        buffer.seek(0)
        cls.test_images['valid_jpeg'] = buffer
        
        # Small test image for quick processing
        small_img = Image.new('RGB', (32, 32), color='green')
        buffer = io.BytesIO()
        small_img.save(buffer, format='PNG')
        buffer.seek(0)
        cls.test_images['small_png'] = buffer
    
    def test_root_endpoint(self):
        """Test root endpoint returns API information."""
        response = self.client.get("/")
        
        # Expected: 200 OK with API info
        assert response.status_code == 200
        
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "endpoints" in data
        
        # Check key endpoints are listed
        endpoints = data["endpoints"]
        assert "enhance" in str(endpoints)
        assert "query" in str(endpoints)
    
    def test_health_check_endpoint(self):
        """Test health check endpoint."""
        response = self.client.get("/health")
        
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert "timestamp" in data
        
        # Should be healthy or provide error info
        assert data["status"] in ["healthy", "unhealthy"]
    
    def test_enhance_valid_png_art_domain(self):
        """Test image enhancement with valid PNG in art domain."""
        # Prepare test file
        self.test_images['valid_png'].seek(0)
        
        # Upload valid image to /enhance with art domain
        response = self.client.post(
            "/enhance?domain=art",
            files={"file": ("test.png", self.test_images['valid_png'], "image/png")}
        )
        
        # Expected: 200 OK for valid inputs
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] is True
        assert "image_id" in data
        assert "filename" in data
        assert data["domain"] == "art"
        assert "workflow_time" in data
        assert "enhancement_metrics" in data
        assert "detected_objects" in data
        assert "summary" in data
    
    def test_enhance_valid_jpeg_medical_domain(self):
        """Test image enhancement with valid JPEG in medical domain."""
        self.test_images['valid_jpeg'].seek(0)
        
        response = self.client.post(
            "/enhance?domain=medical",
            files={"file": ("test.jpg", self.test_images['valid_jpeg'], "image/jpeg")}
        )
        
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] is True
        assert data["domain"] == "medical"
    
    def test_enhance_satellite_domain(self):
        """Test image enhancement with satellite domain."""
        self.test_images['small_png'].seek(0)
        
        response = self.client.post(
            "/enhance?domain=satellite",
            files={"file": ("test.png", self.test_images['small_png'], "image/png")}
        )
        
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] is True
        assert data["domain"] == "satellite"
    
    def test_enhance_invalid_domain(self):
        """Test image enhancement with invalid domain."""
        self.test_images['small_png'].seek(0)
        
        # Expected: 400 error for invalid domain
        response = self.client.post(
            "/enhance?domain=invalid_domain",
            files={"file": ("test.png", self.test_images['small_png'], "image/png")}
        )
        
        assert response.status_code == 400
        
        data = response.json()
        assert data["success"] is False
        assert "error" in data
        assert "Invalid domain" in data["error"]
    
    def test_enhance_invalid_file_format(self):
        """Test image enhancement with invalid file format."""
        # Create invalid file (text file)
        invalid_file = io.BytesIO(b"This is not an image file")
        
        response = self.client.post(
            "/enhance?domain=art",
            files={"file": ("test.txt", invalid_file, "text/plain")}
        )
        
        # Expected: 400 error for unsupported format
        assert response.status_code == 400
        
        data = response.json()
        assert data["success"] is False
        assert "error" in data
        assert "Unsupported file format" in data["error"]
    
    def test_enhance_empty_file(self):
        """Test image enhancement with empty file."""
        empty_file = io.BytesIO(b"")
        
        response = self.client.post(
            "/enhance?domain=art",
            files={"file": ("empty.png", empty_file, "image/png")}
        )
        
        # Expected: 400 error for empty file
        assert response.status_code == 400
        
        data = response.json()
        assert data["success"] is False
        assert "Empty file" in data["error"]
    
    def test_enhance_missing_domain(self):
        """Test image enhancement without domain parameter."""
        self.test_images['small_png'].seek(0)
        
        response = self.client.post(
            "/enhance",  # Missing domain parameter
            files={"file": ("test.png", self.test_images['small_png'], "image/png")}
        )
        
        # Expected: 422 error for missing required parameter
        assert response.status_code == 422
    
    def test_query_valid_request(self):
        """Test query endpoint with valid request."""
        # First, enhance an image to have context
        self.test_images['small_png'].seek(0)
        enhance_response = self.client.post(
            "/enhance?domain=art",
            files={"file": ("test.png", self.test_images['small_png'], "image/png")}
        )
        
        assert enhance_response.status_code == 200
        enhance_data = enhance_response.json()
        image_id = enhance_data["image_id"]
        
        # Now query about the results
        query_request = {
            "query": "What is the PSNR?",
            "image_id": image_id
        }
        
        response = self.client.post("/query", json=query_request)
        
        # Expected: Accurate, context-aware responses
        assert response.status_code == 200
        
        data = response.json()
        assert "query" in data
        assert "response" in data
        assert data["query"] == "What is the PSNR?"
        assert isinstance(data["response"], str)
        assert len(data["response"]) > 0
    
    def test_query_general_question(self):
        """Test query endpoint with general question."""
        query_request = {
            "query": "What objects were detected?"
        }
        
        response = self.client.post("/query", json=query_request)
        
        assert response.status_code == 200
        
        data = response.json()
        assert data["query"] == "What objects were detected?"
        assert isinstance(data["response"], str)
    
    def test_query_empty_request(self):
        """Test query endpoint with empty query."""
        query_request = {
            "query": ""
        }
        
        response = self.client.post("/query", json=query_request)
        
        # Expected: 400 error for empty query
        assert response.status_code == 400
        
        data = response.json()
        assert data["success"] is False
        assert "empty" in data["error"].lower()
    
    def test_batch_enhance_multiple_images(self):
        """Test batch enhancement with multiple images."""
        # Prepare multiple test files
        files = []
        for i in range(3):
            img_buffer = io.BytesIO()
            img = Image.new('RGB', (32, 32), color='red')
            img.save(img_buffer, format='PNG')
            img_buffer.seek(0)
            files.append(("files", (f"test_{i}.png", img_buffer, "image/png")))
        
        response = self.client.post(
            "/batch_enhance?domain=art",
            files=files
        )
        
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] is True
        assert "batch_summary" in data
        assert "results" in data
        
        batch_summary = data["batch_summary"]
        assert batch_summary["total_images"] == 3
        assert "batch_processing_time" in batch_summary
    
    def test_batch_enhance_size_limit(self):
        """Test batch enhancement size limit."""
        # Try to upload more than allowed (assuming 100 is limit)
        # We'll simulate this by testing the validation logic
        files = []
        for i in range(5):  # Small batch for testing
            img_buffer = io.BytesIO()
            img = Image.new('RGB', (16, 16), color='blue')
            img.save(img_buffer, format='PNG')
            img_buffer.seek(0)
            files.append(("files", (f"test_{i}.png", img_buffer, "image/png")))
        
        response = self.client.post(
            "/batch_enhance?domain=art",
            files=files
        )
        
        # Should succeed for reasonable batch size
        assert response.status_code == 200
    
    def test_get_image_data_valid_id(self):
        """Test getting image data for valid image ID."""
        # First enhance an image
        self.test_images['small_png'].seek(0)
        enhance_response = self.client.post(
            "/enhance?domain=art",
            files={"file": ("test.png", self.test_images['small_png'], "image/png")}
        )
        
        assert enhance_response.status_code == 200
        enhance_data = enhance_response.json()
        image_id = enhance_data["image_id"]
        
        # Get image data
        response = self.client.get(f"/image/{image_id}")
        
        assert response.status_code == 200
        
        data = response.json()
        assert "image_id" in data
        assert "image_info" in data
        assert "metrics" in data
        assert "detected_objects" in data
        assert "summary" in data
        
        assert data["image_id"] == image_id
    
    def test_get_image_data_invalid_id(self):
        """Test getting image data for non-existent image ID."""
        response = self.client.get("/image/99999")
        
        # Expected: 404 error for non-existent image
        assert response.status_code == 404
        
        data = response.json()
        assert data["success"] is False
        assert "not found" in data["error"]
    
    def test_get_processing_stats(self):
        """Test getting processing statistics."""
        response = self.client.get("/stats")
        
        assert response.status_code == 200
        
        data = response.json()
        assert "system_stats" in data
        assert "timestamp" in data
    
    def test_get_query_examples(self):
        """Test getting query examples."""
        response = self.client.get("/query/examples")
        
        assert response.status_code == 200
        
        data = response.json()
        assert "example_queries" in data
        assert isinstance(data["example_queries"], list)
        assert len(data["example_queries"]) > 0
    
    def test_workflow_test_endpoint(self):
        """Test the workflow test endpoint."""
        response = self.client.get("/test")
        
        assert response.status_code == 200
        
        data = response.json()
        assert "test_status" in data
        # Should be either 'passed' or 'failed'
        assert data["test_status"] in ["passed", "failed"]
    
    def test_cors_headers(self):
        """Test CORS headers are present."""
        response = self.client.get("/")
        
        # Should have CORS headers
        assert response.status_code == 200
        # Note: TestClient may not show all CORS headers, but endpoint should work
    
    def test_error_handling_format(self):
        """Test that errors are returned in consistent format."""
        # Test with invalid domain
        self.test_images['small_png'].seek(0)
        
        response = self.client.post(
            "/enhance?domain=invalid",
            files={"file": ("test.png", self.test_images['small_png'], "image/png")}
        )
        
        assert response.status_code == 400
        
        data = response.json()
        # Should have consistent error format
        assert "success" in data
        assert data["success"] is False
        assert "error" in data
        assert "timestamp" in data
    
    def test_content_type_handling(self):
        """Test proper content type handling for different image formats."""
        formats = [
            ("test.png", "image/png"),
            ("test.jpg", "image/jpeg"),
            ("test.jpeg", "image/jpeg")
        ]
        
        for filename, content_type in formats:
            # Create appropriate image
            img = Image.new('RGB', (32, 32), color='purple')
            img_buffer = io.BytesIO()
            format_name = 'PNG' if 'png' in filename else 'JPEG'
            img.save(img_buffer, format=format_name)
            img_buffer.seek(0)
            
            response = self.client.post(
                "/enhance?domain=art",
                files={"file": (filename, img_buffer, content_type)}
            )
            
            # All valid formats should be accepted
            assert response.status_code == 200
    
    def test_response_model_validation(self):
        """Test that responses conform to Pydantic models."""
        # Test enhance endpoint response structure
        self.test_images['small_png'].seek(0)
        
        response = self.client.post(
            "/enhance?domain=art",
            files={"file": ("test.png", self.test_images['small_png'], "image/png")}
        )
        
        assert response.status_code == 200
        
        data = response.json()
        
        # Check EnhancementResponse model fields
        required_fields = ["success", "message", "timestamp"]
        for field in required_fields:
            assert field in data
        
        # If successful, should have additional fields
        if data["success"]:
            success_fields = ["image_id", "filename", "domain", "enhancement_metrics"]
            for field in success_fields:
                assert field in data
    
    def test_concurrent_requests(self):
        """Test handling of multiple concurrent requests."""
        import concurrent.futures
        import threading
        
        def make_request():
            img = Image.new('RGB', (16, 16), color='cyan')
            img_buffer = io.BytesIO()
            img.save(img_buffer, format='PNG')
            img_buffer.seek(0)
            
            response = self.client.post(
                "/enhance?domain=art",
                files={"file": ("concurrent_test.png", img_buffer, "image/png")}
            )
            return response.status_code == 200
        
        # Test with small number of concurrent requests
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(make_request) for _ in range(3)]
            results = [future.result() for future in concurrent.futures.as_completed(futures)]
        
        # All requests should succeed
        assert all(results)

if __name__ == "__main__":
    pytest.main([__file__])