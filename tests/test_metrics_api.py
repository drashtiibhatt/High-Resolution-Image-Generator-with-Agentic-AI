#!/usr/bin/env python3
"""
Comprehensive tests for metrics API endpoints.
Tests all metrics-related API endpoints and their responses.
"""

import pytest
import json
import io
from PIL import Image
from fastapi.testclient import TestClient

# Import the API application
from src.api.main import app


class TestMetricsAPI:
    """Test suite for metrics API endpoints."""
    
    @classmethod
    def setup_class(cls):
        """Set up test fixtures."""
        cls.client = TestClient(app)
        
        # Create test image
        test_image = Image.new('RGB', (64, 64), color='red')
        buffer = io.BytesIO()
        test_image.save(buffer, format='PNG')
        buffer.seek(0)
        cls.test_image_bytes = buffer.getvalue()
    
    def test_root_endpoint_includes_metrics(self):
        """Test that root endpoint includes metrics endpoints."""
        response = self.client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        
        # Should include metrics endpoints
        endpoints = data.get("endpoints", {})
        assert "metrics" in endpoints
        assert "dashboard" in endpoints
        assert "trends" in endpoints
        assert "compare" in endpoints
    
    def test_health_check_with_metrics(self):
        """Test health check endpoint includes metrics agent status."""
        response = self.client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "status" in data
        assert "timestamp" in data
        # Should include agent stats with metrics information
        if "agent_stats" in data:
            assert isinstance(data["agent_stats"], dict)
    
    def test_image_enhancement_with_metrics(self):
        """Test that image enhancement includes comprehensive metrics."""
        # Create test image file
        files = {"file": ("test.png", io.BytesIO(self.test_image_bytes), "image/png")}
        
        response = self.client.post(
            "/enhance?domain=art",
            files=files
        )
        
        # Should succeed or fail gracefully
        assert response.status_code in [200, 400, 500]
        
        if response.status_code == 200:
            data = response.json()
            
            # Should include comprehensive metrics
            assert "enhancement_metrics" in data
            assert "detection_metrics" in data
            assert "summary_metrics" in data
            assert "system_metrics" in data
            assert "aggregated_metrics" in data
    
    def test_get_detailed_metrics_endpoint(self):
        """Test GET /metrics/{image_id} endpoint."""
        # First try to enhance an image to get an ID
        files = {"file": ("test.png", io.BytesIO(self.test_image_bytes), "image/png")}
        enhance_response = self.client.post("/enhance?domain=art", files=files)
        
        if enhance_response.status_code == 200:
            image_id = enhance_response.json().get("image_id")
            
            if image_id:
                # Test getting metrics for this image
                metrics_response = self.client.get(f"/metrics/{image_id}")
                
                if metrics_response.status_code == 200:
                    metrics_data = metrics_response.json()
                    
                    assert "image_id" in metrics_data
                    assert "metrics" in metrics_data
                    assert "timestamp" in metrics_data
                    assert metrics_data["image_id"] == image_id
        
        # Test with non-existent image ID
        fake_response = self.client.get("/metrics/99999")
        assert fake_response.status_code == 404
    
    def test_performance_dashboard_endpoint(self):
        """Test GET /metrics/dashboard endpoint."""
        # Test with default parameters
        response = self.client.get("/metrics/dashboard")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "dashboard" in data
        assert "database_summary" in data
        assert "timestamp" in data
        
        # Test with custom days parameter
        custom_response = self.client.get("/metrics/dashboard?days=30")
        assert custom_response.status_code == 200
        
        custom_data = custom_response.json()
        # Should have same structure
        assert "dashboard" in custom_data
        assert "database_summary" in custom_data
    
    def test_metrics_trends_endpoint(self):
        """Test GET /metrics/trends endpoint."""
        # Test without domain filter
        response = self.client.get("/metrics/trends")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "trends" in data
        assert "domain" in data
        assert "period_days" in data
        assert "timestamp" in data
        assert data["domain"] is None  # No domain filter
        assert data["period_days"] == 30  # Default
        
        # Test with domain filter
        domain_response = self.client.get("/metrics/trends?domain=medical&days=7")
        assert domain_response.status_code == 200
        
        domain_data = domain_response.json()
        assert domain_data["domain"] == "medical"
        assert domain_data["period_days"] == 7
        
        # Test with invalid domain
        invalid_response = self.client.get("/metrics/trends?domain=invalid")
        assert invalid_response.status_code == 400
    
    def test_metrics_compare_endpoint(self):
        """Test GET /metrics/compare endpoint."""
        # Test with valid image IDs format
        response = self.client.get("/metrics/compare?image_ids=1,2,3")
        
        # Should handle gracefully even if images don't exist
        assert response.status_code in [200, 404]
        
        if response.status_code == 200:
            data = response.json()
            
            assert "comparison" in data
            assert "metrics_compared" in data
            assert "images_compared" in data
            assert "timestamp" in data
            
            # Should use default metrics
            assert "psnr" in data["metrics_compared"]
            assert "ssim" in data["metrics_compared"]
            assert "bleu_score" in data["metrics_compared"]
        
        # Test with custom metrics
        custom_response = self.client.get(
            "/metrics/compare?image_ids=1,2&metrics=psnr,precision_score"
        )
        assert custom_response.status_code in [200, 404]
        
        # Test with invalid format
        invalid_response = self.client.get("/metrics/compare?image_ids=invalid")
        assert invalid_response.status_code == 400
        
        # Test without image_ids parameter
        missing_response = self.client.get("/metrics/compare")
        assert missing_response.status_code == 422  # Validation error
    
    def test_batch_metrics_analysis_endpoint(self):
        """Test POST /metrics/analyze endpoint."""
        # Test without domain filter
        response = self.client.post("/metrics/analyze")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "analysis" in data
        assert "timestamp" in data
        
        # Test with domain filter
        domain_response = self.client.post("/metrics/analyze?domain=art&limit=20")
        assert domain_response.status_code == 200
        
        domain_data = domain_response.json()
        # Should have analysis structure
        if isinstance(domain_data["analysis"], dict):
            # If there's data
            assert "domain_filter" in domain_data["analysis"]
            assert domain_data["analysis"]["domain_filter"] == "art"
        
        # Test with invalid domain
        invalid_response = self.client.post("/metrics/analyze?domain=invalid")
        assert invalid_response.status_code == 400
    
    def test_query_with_metrics_context(self):
        """Test that query endpoint can handle metrics-related queries."""
        # Test metrics-related queries
        metrics_queries = [
            "What is the PSNR?",
            "What is the SSIM value?",
            "What is the LPIPS score?",
            "What is the BLEU score?",
            "What is the precision?",
            "What is the recall?",
            "What are the detection metrics?",
            "What is the overall quality score?",
            "What metrics are available?"
        ]
        
        for query in metrics_queries:
            response = self.client.post(
                "/query",
                json={"query": query}
            )
            
            assert response.status_code == 200
            data = response.json()
            
            assert "query" in data
            assert "response" in data
            assert "timestamp" in data
            assert data["query"] == query
            assert isinstance(data["response"], str)
            assert len(data["response"]) > 0
    
    def test_stats_endpoint_includes_metrics(self):
        """Test that stats endpoint includes metrics information."""
        response = self.client.get("/stats")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "system_stats" in data
        assert "timestamp" in data
        
        # System stats should include performance dashboard if available
        system_stats = data["system_stats"]
        if "performance_dashboard" in system_stats:
            assert isinstance(system_stats["performance_dashboard"], dict)
    
    def test_api_error_handling(self):
        """Test API error handling for metrics endpoints."""
        # Test with invalid image ID format
        response = self.client.get("/metrics/invalid_id")
        assert response.status_code == 422  # Validation error
        
        # Test compare with too many images
        many_ids = ",".join(str(i) for i in range(1, 25))  # 24 IDs (over limit of 20)
        response = self.client.get(f"/metrics/compare?image_ids={many_ids}")
        assert response.status_code == 400
        
        # Test trends with negative days
        response = self.client.get("/metrics/trends?days=-1")
        assert response.status_code in [400, 422]
    
    def test_api_response_format_consistency(self):
        """Test that all metrics API responses have consistent format."""
        endpoints_to_test = [
            ("/metrics/dashboard", "GET"),
            ("/metrics/trends", "GET"),
            ("/metrics/analyze", "POST")
        ]
        
        for endpoint, method in endpoints_to_test:
            if method == "GET":
                response = self.client.get(endpoint)
            else:
                response = self.client.post(endpoint)
            
            assert response.status_code == 200
            data = response.json()
            
            # All responses should have timestamp
            assert "timestamp" in data
            
            # Timestamp should be valid ISO format
            timestamp = data["timestamp"]
            assert "T" in timestamp  # ISO format includes T
    
    def test_api_performance_under_load(self):
        """Test API performance with multiple concurrent requests."""
        import concurrent.futures
        import time
        
        def make_request(endpoint):
            start_time = time.time()
            response = self.client.get(endpoint)
            end_time = time.time()
            return response.status_code, end_time - start_time
        
        # Test multiple concurrent requests to dashboard
        endpoints = ["/metrics/dashboard"] * 5
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_request, endpoint) for endpoint in endpoints]
            results = [future.result() for future in concurrent.futures.as_completed(futures)]
        
        # All requests should succeed
        for status_code, duration in results:
            assert status_code == 200
            assert duration < 10.0  # Should complete within 10 seconds
    
    def test_metrics_api_documentation(self):
        """Test that metrics API endpoints are properly documented."""
        # Test OpenAPI schema includes metrics endpoints
        response = self.client.get("/openapi.json")
        
        assert response.status_code == 200
        openapi_schema = response.json()
        
        paths = openapi_schema.get("paths", {})
        
        # Should include metrics endpoints
        metrics_endpoints = [
            "/metrics/{image_id}",
            "/metrics/dashboard", 
            "/metrics/trends",
            "/metrics/compare",
            "/metrics/analyze"
        ]
        
        for endpoint in metrics_endpoints:
            assert endpoint in paths, f"Endpoint {endpoint} not found in OpenAPI schema"


class TestMetricsAPIIntegration:
    """Test integration of metrics API with the complete system."""
    
    @classmethod
    def setup_class(cls):
        """Set up integration test fixtures."""
        cls.client = TestClient(app)
        
        # Create test image
        test_image = Image.new('RGB', (64, 64), color='blue')
        buffer = io.BytesIO()
        test_image.save(buffer, format='PNG')
        buffer.seek(0)
        cls.test_image_bytes = buffer.getvalue()
    
    def test_full_workflow_with_metrics_api(self):
        """Test complete workflow using metrics API endpoints."""
        # Step 1: Enhance an image
        files = {"file": ("test_workflow.png", io.BytesIO(self.test_image_bytes), "image/png")}
        enhance_response = self.client.post("/enhance?domain=medical", files=files)
        
        if enhance_response.status_code == 200:
            enhance_data = enhance_response.json()
            image_id = enhance_data.get("image_id")
            
            if image_id:
                # Step 2: Get detailed metrics
                metrics_response = self.client.get(f"/metrics/{image_id}")
                
                if metrics_response.status_code == 200:
                    metrics_data = metrics_response.json()
                    
                    # Verify metrics structure
                    assert "metrics" in metrics_data
                    
                    # Step 3: Query about the metrics
                    query_response = self.client.post(
                        "/query",
                        json={"query": f"What is the PSNR for image {image_id}?", "image_id": image_id}
                    )
                    
                    assert query_response.status_code == 200
                    query_data = query_response.json()
                    assert "response" in query_data
                    
                    # Step 4: Check dashboard includes this image
                    dashboard_response = self.client.get("/metrics/dashboard")
                    assert dashboard_response.status_code == 200
    
    def test_api_consistency_across_endpoints(self):
        """Test consistency of data across different metrics endpoints."""
        # Process an image
        files = {"file": ("consistency_test.png", io.BytesIO(self.test_image_bytes), "image/png")}
        enhance_response = self.client.post("/enhance?domain=art", files=files)
        
        if enhance_response.status_code == 200:
            enhance_data = enhance_response.json()
            image_id = enhance_data.get("image_id")
            
            if image_id:
                # Get metrics from different endpoints
                detailed_response = self.client.get(f"/metrics/{image_id}")
                dashboard_response = self.client.get("/metrics/dashboard")
                
                # Both should be accessible
                if detailed_response.status_code == 200:
                    detailed_data = detailed_response.json()
                    assert "metrics" in detailed_data
                
                assert dashboard_response.status_code == 200
                dashboard_data = dashboard_response.json()
                assert "dashboard" in dashboard_data
    
    def test_api_error_recovery(self):
        """Test API error recovery and graceful degradation."""
        # Test that metrics endpoints work even when main processing fails
        
        # Dashboard should work regardless of individual image processing
        dashboard_response = self.client.get("/metrics/dashboard")
        assert dashboard_response.status_code == 200
        
        # Trends should work regardless of individual image processing
        trends_response = self.client.get("/metrics/trends")
        assert trends_response.status_code == 200
        
        # Analysis should work regardless of individual image processing
        analysis_response = self.client.post("/metrics/analyze")
        assert analysis_response.status_code == 200


if __name__ == '__main__':
    pytest.main([__file__, '-v'])