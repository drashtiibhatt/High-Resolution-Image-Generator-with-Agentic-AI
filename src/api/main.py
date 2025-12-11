"""
FastAPI main application for Image Enhancement API.
Provides endpoints for image upload, enhancement, and query answering.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import logging
import io
import os
import sqlite3
from datetime import datetime

from ..agent.image_enhancement_agent import image_agent
from ..agent.metrics_agent import MetricsAgent
from ..storage.database import db_manager
from ..validation.dataset_metrics import DatasetValidator, validate_all_datasets
from ..reports.pdf_generator import PDFReportGenerator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize metrics agent
metrics_agent = MetricsAgent()

# Initialize PDF report generator
pdf_generator = PDFReportGenerator()

# Initialize FastAPI app
app = FastAPI(
    title="High-Resolution Image Generator with Agentic AI",
    description="AI-powered image enhancement system with object detection, summarization, and query answering",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class QueryRequest(BaseModel):
    query: str
    image_id: Optional[int] = None

class QueryResponse(BaseModel):
    query: str
    response: str
    image_id: Optional[int] = None
    timestamp: str

class EnhancementResponse(BaseModel):
    success: bool
    message: str
    image_id: Optional[int] = None
    filename: Optional[str] = None
    domain: Optional[str] = None
    workflow_time: Optional[float] = None
    enhancement_metrics: Optional[Dict] = None
    detected_objects: Optional[List[Dict]] = None
    object_count: Optional[int] = None
    summary: Optional[str] = None
    error: Optional[str] = None
    timestamp: str

class BatchRequest(BaseModel):
    images: List[Dict]  # List of image data

# Helper functions
def validate_domain(domain: str) -> str:
    """Validate and normalize domain."""
    valid_domains = ['art', 'medical', 'satellite']
    domain = domain.lower().strip()
    
    if domain not in valid_domains:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid domain. Must be one of: {', '.join(valid_domains)}"
        )
    
    return domain

def validate_file_format(filename: str) -> str:
    """Validate and extract file format."""
    allowed_formats = ['.png', '.jpg', '.jpeg', '.tiff', '.tif', '.dcm', '.dicom']
    file_ext = os.path.splitext(filename)[1].lower()
    
    if file_ext not in allowed_formats:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format. Allowed formats: {', '.join(allowed_formats)}"
        )
    
    # Map to standard format names
    format_mapping = {
        '.png': 'PNG',
        '.jpg': 'JPEG',
        '.jpeg': 'JPEG', 
        '.tiff': 'TIFF',
        '.tif': 'TIFF',
        '.dcm': 'DICOM',
        '.dicom': 'DICOM'
    }
    
    return format_mapping[file_ext]

# API Routes

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "High-Resolution Image Generator with Agentic AI",
        "version": "1.0.0",
        "status": "active",
        "endpoints": {
            "enhance": "/enhance - Upload and enhance images",
            "query": "/query - Ask questions about results", 
            "batch_enhance": "/batch_enhance - Process multiple images",
            "image_data": "/image/{image_id} - Get image data",
            "stats": "/stats - Get processing statistics",
            "metrics": "/metrics/{image_id} - Get detailed metrics for image",
            "dashboard": "/metrics/dashboard - Get performance dashboard",
            "trends": "/metrics/trends - Get metrics trends",
            "compare": "/metrics/compare - Compare metrics across images",
            "report": "/report/{image_id} - Generate PDF report for image"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        stats = image_agent.get_processing_stats()
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "agent_stats": stats
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

@app.post("/enhance", response_model=EnhancementResponse)
async def enhance_image(
    file: UploadFile = File(...),
    domain: str = Query(..., description="Image domain: art, medical, or satellite")
):
    """
    Upload and enhance an image through the complete AI workflow.
    
    - **file**: Image file (PNG, JPEG, DICOM, TIFF)
    - **domain**: Image domain (art, medical, satellite)
    
    Returns complete processing results including enhancement metrics, 
    detected objects, and generated summary.
    """
    try:
        # Validate inputs
        domain = validate_domain(domain)
        format_type = validate_file_format(file.filename)
        
        # Read file bytes
        file_bytes = await file.read()
        
        if len(file_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
        
        # Check file size (limit to 50MB)
        if len(file_bytes) > 50 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File too large (max 50MB)")
        
        logger.info(f"Processing upload: {file.filename} ({domain} domain)")
        
        # Process image through complete workflow
        result = image_agent.process_image(
            image_bytes=file_bytes,
            filename=file.filename,
            domain=domain,
            format_type=format_type
        )
        
        # Format response
        if result.get('success'):
            return EnhancementResponse(
                success=True,
                message=f"Image enhanced successfully",
                image_id=result.get('image_id'),
                filename=result.get('filename'),
                domain=result.get('domain'),
                workflow_time=result.get('workflow_time'),
                enhancement_metrics=result.get('enhancement_metrics'),
                detected_objects=result.get('detected_objects'),
                object_count=result.get('object_count'),
                summary=result.get('summary'),
                timestamp=result.get('timestamp')
            )
        else:
            return EnhancementResponse(
                success=False,
                message="Image processing failed",
                error=result.get('error'),
                filename=file.filename,
                domain=domain,
                timestamp=datetime.now().isoformat()
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/query", response_model=QueryResponse)
async def query_results(request: QueryRequest):
    """
    Ask questions about image processing results.
    
    - **query**: Natural language question
    - **image_id**: Optional specific image ID to query about
    
    Examples:
    - "What is the PSNR of image 123?"
    - "What objects were detected?"
    - "Show me the summary"
    """
    try:
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        logger.info(f"Processing query: {request.query}")
        
        # Get response from query agent
        response = image_agent.query_results(request.query, request.image_id)
        
        return QueryResponse(
            query=request.query,
            response=response,
            image_id=request.image_id,
            timestamp=datetime.now().isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=f"Query processing error: {str(e)}")

@app.post("/batch_enhance")
async def batch_enhance_images(files: List[UploadFile] = File(...), 
                             domain: str = Query(...)):
    """
    Process multiple images in batch.
    
    - **files**: List of image files
    - **domain**: Domain for all images (art, medical, satellite)
    """
    try:
        # Validate domain
        domain = validate_domain(domain)
        
        # Limit batch size
        if len(files) > 100:
            raise HTTPException(status_code=400, detail="Batch size limited to 100 images")
        
        # Prepare image data
        image_data_list = []
        for file in files:
            # Validate file format
            format_type = validate_file_format(file.filename)
            
            # Read bytes
            file_bytes = await file.read()
            
            if len(file_bytes) == 0:
                continue  # Skip empty files
            
            image_data_list.append({
                'image_bytes': file_bytes,
                'filename': file.filename,
                'domain': domain,
                'format_type': format_type
            })
        
        if not image_data_list:
            raise HTTPException(status_code=400, detail="No valid images to process")
        
        logger.info(f"Processing batch of {len(image_data_list)} images")
        
        # Process batch
        batch_results = image_agent.process_batch_images(image_data_list)
        
        return {
            "success": True,
            "message": f"Batch processing completed",
            "batch_summary": batch_results['batch_summary'],
            "results": batch_results['results'],
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in batch processing: {e}")
        raise HTTPException(status_code=500, detail=f"Batch processing error: {str(e)}")

@app.get("/image/{image_id}")
async def get_image_data(image_id: int):
    """
    Get complete data for a specific image.
    
    - **image_id**: Image ID from enhancement response
    """
    try:
        # Get image data from database
        image_data = image_agent.get_image_results(image_id)
        
        if not image_data:
            raise HTTPException(status_code=404, detail=f"Image {image_id} not found")
        
        # Format response (exclude binary image data for API response)
        response_data = {
            'image_id': image_id,
            'image_info': {
                'filename': image_data['image']['filename'],
                'image_type': image_data['image']['image_type'],
                'format': image_data['image']['format'],
                'original_size': image_data['image']['original_size'],
                'enhanced_size': image_data['image']['enhanced_size'],
                'upload_timestamp': image_data['image']['upload_timestamp'],
                'processing_timestamp': image_data['image']['processing_timestamp']
            },
            'metrics': image_data['metrics'],
            'detected_objects': image_data['objects'],
            'summary': image_data['summary']
        }
        
        return response_data
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting image data: {e}")
        raise HTTPException(status_code=500, detail=f"Error retrieving image data: {str(e)}")

@app.get("/stats")
async def get_processing_stats():
    """Get overall processing statistics and system status."""
    try:
        stats = image_agent.get_processing_stats()
        return {
            "system_stats": stats,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=f"Error getting stats: {str(e)}")

@app.get("/query/examples")
async def get_query_examples():
    """Get list of example queries users can ask."""
    try:
        examples = image_agent.query_agent.get_available_queries()
        return {
            "example_queries": examples,
            "description": "Examples of questions you can ask about your processed images"
        }
    except Exception as e:
        logger.error(f"Error getting query examples: {e}")
        return {"example_queries": [], "error": str(e)}

@app.get("/metrics/{image_id}")
async def get_detailed_metrics(image_id: int):
    """
    Get comprehensive metrics for a specific image with formatted display.
    
    - **image_id**: Image ID from enhancement response
    
    Returns detailed metrics including enhancement, detection, summary, and system performance data.
    """
    try:
        # Get image data from database
        image_data = db_manager.get_image_data(image_id)
        
        if not image_data or not image_data['metrics']:
            raise HTTPException(status_code=404, detail=f"No metrics found for image {image_id}")
        
        metrics = image_data['metrics']
        
        # Format comprehensive metrics display
        formatted_metrics = {
            "image_info": {
                "image_id": image_id,
                "filename": image_data['image']['filename'],
                "domain": metrics.get('domain', 'Unknown'),
                "model_used": metrics.get('model_used', 'Unknown'),
                "processing_time": f"{metrics.get('processing_time', 0):.3f} seconds"
            },
            
            "dimensions_and_size": {
                "original": {
                    "dimensions": metrics.get('original_dimensions', 'Unknown'),
                    "width": metrics.get('original_width', 0),
                    "height": metrics.get('original_height', 0),
                    "pixels": metrics.get('original_pixels', 0),
                    "file_size_bytes": metrics.get('original_file_size_bytes', 0),
                    "file_size_kb": metrics.get('original_file_size_kb', 0)
                },
                "enhanced": {
                    "dimensions": metrics.get('enhanced_dimensions', 'Unknown'),
                    "width": metrics.get('enhanced_width', 0),
                    "height": metrics.get('enhanced_height', 0),
                    "pixels": metrics.get('enhanced_pixels', 0),
                    "file_size_bytes": metrics.get('enhanced_file_size_bytes', 0),
                    "file_size_kb": metrics.get('enhanced_file_size_kb', 0)
                },
                "improvements": {
                    "scale_factor_width": f"{metrics.get('scale_factor_width', 0)}x",
                    "scale_factor_height": f"{metrics.get('scale_factor_height', 0)}x",
                    "scale_factor_area": f"{metrics.get('scale_factor_area', 0)}x",
                    "resolution_improvement": metrics.get('resolution_improvement', '0%'),
                    "pixels_added": metrics.get('pixels_added', 0),
                    "file_size_increase": f"{metrics.get('file_size_increase', 0)}x",
                    "file_size_difference_kb": f"+{metrics.get('file_size_difference_kb', 0)} KB",
                    "file_size_difference_bytes": f"+{metrics.get('file_size_difference_bytes', 0)} bytes"
                }
            },
            
            "quality_metrics": {
                "psnr": {
                    "value": metrics.get('psnr', 0),
                    "unit": "dB",
                    "description": "Peak Signal-to-Noise Ratio (higher = better)",
                    "target": "≥35 dB for excellent quality"
                },
                "ssim": {
                    "value": metrics.get('ssim', 0),
                    "unit": "ratio",
                    "description": "Structural Similarity Index (0-1, higher = better)",
                    "target": "≥0.92 for excellent similarity"
                },
                "mse": {
                    "value": metrics.get('mse', 0),
                    "unit": "squared error",
                    "description": "Mean Squared Error (lower = better)",
                    "target": "≤100 for excellent quality"
                },
                "lpips": {
                    "value": metrics.get('lpips', 0),
                    "unit": "perceptual distance",
                    "description": "Learned Perceptual Image Patch Similarity (lower = better)",
                    "target": "≤0.10 for excellent perceptual similarity"
                }
            },
            
            "detection_metrics": {
                "precision_score": metrics.get('precision_score', 0),
                "recall_score": metrics.get('recall_score', 0),
                "f1_score": metrics.get('f1_score', 0),
                "objects_detected": metrics.get('objects_detected', 0)
            },
            
            "summary_quality": {
                "bleu_score": metrics.get('bleu_score', 0),
                "rouge_l_score": metrics.get('rouge_l_score', 0),
                "summary_length": metrics.get('summary_length', 0)
            },
            
            "performance": {
                "enhancement_time": f"{metrics.get('enhancement_time', 0):.3f} seconds",
                "detection_time": f"{metrics.get('detection_time', 0):.3f} seconds", 
                "summarization_time": f"{metrics.get('summarization_time', 0):.3f} seconds",
                "total_processing_time": f"{metrics.get('total_processing_time', 0):.3f} seconds",
                "overall_pass_rate": f"{metrics.get('overall_pass_rate', 0):.2%}"
            }
        }
        
        return {
            "image_id": image_id,
            "comprehensive_metrics": formatted_metrics,
            "raw_metrics": metrics,
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting detailed metrics: {e}")
        raise HTTPException(status_code=500, detail=f"Error retrieving metrics: {str(e)}")

@app.get("/metrics/dashboard")
async def get_performance_dashboard(days: int = Query(7, description="Number of days to include in analysis")):
    """
    Get system-wide performance dashboard.
    
    - **days**: Number of days to include in the analysis (default: 7)
    
    Returns comprehensive performance metrics across all domains.
    """
    try:
        # Get dashboard data from metrics agent
        dashboard_data = metrics_agent.get_performance_dashboard(days)
        
        # Also get database summary
        db_summary = db_manager.get_performance_summary(days)
        
        return {
            "dashboard": dashboard_data,
            "database_summary": db_summary,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error generating dashboard: {e}")
        raise HTTPException(status_code=500, detail=f"Dashboard error: {str(e)}")

@app.get("/metrics/trends")
async def get_metrics_trends(
    domain: Optional[str] = Query(None, description="Filter by domain (medical/art/satellite)"),
    days: int = Query(30, description="Number of days to analyze")
):
    """
    Get metrics trends over time.
    
    - **domain**: Optional domain filter (medical/art/satellite)
    - **days**: Number of days to analyze (default: 30)
    
    Returns trend data for metrics over the specified time period.
    """
    try:
        if domain:
            domain = validate_domain(domain)
        
        # Get trends from database
        trends = db_manager.get_metrics_trends(domain, days)
        
        return {
            "trends": trends,
            "domain": domain,
            "period_days": days,
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting trends: {e}")
        raise HTTPException(status_code=500, detail=f"Trends error: {str(e)}")

@app.get("/metrics/compare")
async def compare_metrics(
    image_ids: str = Query(..., description="Comma-separated list of image IDs to compare"),
    metrics: Optional[str] = Query("psnr,ssim,bleu_score", description="Comma-separated list of metrics to compare")
):
    """
    Compare metrics across multiple images.
    
    - **image_ids**: Comma-separated list of image IDs (e.g., "1,2,3")
    - **metrics**: Comma-separated list of metrics to compare (default: "psnr,ssim,bleu_score")
    
    Returns comparative analysis of specified metrics across the given images.
    """
    try:
        # Parse image IDs
        try:
            id_list = [int(x.strip()) for x in image_ids.split(',') if x.strip()]
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid image IDs format")
        
        if not id_list:
            raise HTTPException(status_code=400, detail="No valid image IDs provided")
        
        if len(id_list) > 20:
            raise HTTPException(status_code=400, detail="Maximum 20 images can be compared at once")
        
        # Parse metrics
        metric_list = [x.strip() for x in metrics.split(',') if x.strip()]
        
        # Get data for each image
        comparison_data = []
        for image_id in id_list:
            image_data = db_manager.get_image_data(image_id)
            if image_data and image_data['metrics']:
                comparison_data.append({
                    'image_id': image_id,
                    'filename': image_data['image']['filename'],
                    'domain': image_data['metrics']['domain'],
                    'metrics': {metric: image_data['metrics'].get(metric) for metric in metric_list}
                })
        
        if not comparison_data:
            raise HTTPException(status_code=404, detail="No valid images found for comparison")
        
        return {
            "comparison": comparison_data,
            "metrics_compared": metric_list,
            "images_compared": len(comparison_data),
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error comparing metrics: {e}")
        raise HTTPException(status_code=500, detail=f"Comparison error: {str(e)}")

@app.post("/metrics/analyze")
async def analyze_batch_metrics(
    domain: Optional[str] = Query(None, description="Filter by domain"),
    limit: int = Query(50, description="Maximum number of images to analyze")
):
    """
    Perform batch metrics analysis.
    
    - **domain**: Optional domain filter (medical/art/satellite)
    - **limit**: Maximum number of recent images to analyze (default: 50)
    
    Returns comprehensive analysis of recent metrics including trends and quality assessment.
    """
    try:
        if domain:
            domain = validate_domain(domain)
        
        # Get recent metrics data
        if domain:
            metrics_data = db_manager.get_metrics_by_domain(domain, limit)
        else:
            # Get recent metrics across all domains
            with sqlite3.connect(db_manager.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT m.*, i.filename, i.image_type 
                    FROM metrics m
                    JOIN images i ON m.image_id = i.id
                    ORDER BY m.created_at DESC 
                    LIMIT ?
                ''', (limit,))
                metrics_data = [dict(row) for row in cursor.fetchall()]
        
        if not metrics_data:
            return {
                "analysis": "No metrics data available for analysis",
                "domain": domain,
                "timestamp": datetime.now().isoformat()
            }
        
        # Analyze the data
        analysis = {
            "total_images": len(metrics_data),
            "domain_filter": domain,
            "average_metrics": {},
            "quality_distribution": {},
            "performance_summary": {}
        }
        
        # Calculate averages
        numeric_metrics = ['psnr', 'ssim', 'lpips', 'mse', 'precision_score', 'recall_score', 
                          'bleu_score', 'rouge_l_score', 'total_processing_time', 'overall_pass_rate']
        
        for metric in numeric_metrics:
            values = [row[metric] for row in metrics_data if row.get(metric) is not None]
            if values:
                analysis['average_metrics'][metric] = {
                    'mean': round(sum(values) / len(values), 4),
                    'min': round(min(values), 4),
                    'max': round(max(values), 4),
                    'samples': len(values)
                }
        
        # Quality distribution
        pass_rates = [row['overall_pass_rate'] for row in metrics_data if row.get('overall_pass_rate') is not None]
        if pass_rates:
            analysis['quality_distribution'] = {
                'excellent': len([r for r in pass_rates if r >= 0.9]),
                'good': len([r for r in pass_rates if 0.7 <= r < 0.9]),
                'fair': len([r for r in pass_rates if 0.5 <= r < 0.7]),
                'poor': len([r for r in pass_rates if r < 0.5])
            }
        
        return {
            "analysis": analysis,
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in batch analysis: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis error: {str(e)}")

@app.get("/test")
async def test_workflow():
    """Test the complete workflow with a simple test case."""
    try:
        test_result = image_agent.test_workflow()
        return test_result
    except Exception as e:
        logger.error(f"Error in workflow test: {e}")
        return {
            "test_status": "failed",
            "error": str(e)
        }

@app.post("/validation/dataset")
async def validate_dataset_endpoint(
    dataset_path: str,
    domain: str,
    max_samples: Optional[int] = None,
    output_dir: Optional[str] = None
):
    """
    Validate a dataset against system metrics.
    
    - **dataset_path**: Path to dataset directory
    - **domain**: Domain type (medical/art/satellite)  
    - **max_samples**: Optional limit on number of samples to process
    - **output_dir**: Optional directory to save detailed results
    
    Returns comprehensive validation metrics for the dataset.
    """
    try:
        # Validate domain
        domain = validate_domain(domain)
        
        # Check if dataset path exists
        if not os.path.exists(dataset_path):
            raise HTTPException(status_code=400, detail=f"Dataset path does not exist: {dataset_path}")
        
        # Initialize validator
        validator = DatasetValidator()
        
        # Run validation
        logger.info(f"Starting dataset validation for {dataset_path} in {domain} domain")
        
        dataset_metrics = validator.validate_dataset(
            dataset_path=dataset_path,
            domain=domain,
            max_samples=max_samples,
            output_dir=output_dir
        )
        
        # Convert dataclass to dict for JSON response
        from dataclasses import asdict
        metrics_dict = asdict(dataset_metrics)
        
        return {
            "success": True,
            "validation_results": metrics_dict,
            "summary": {
                "dataset_name": dataset_metrics.dataset_name,
                "domain": dataset_metrics.domain,
                "overall_assessment": dataset_metrics.quality_assessment,
                "pass_rate": dataset_metrics.overall_pass_rate,
                "samples_processed": f"{dataset_metrics.processed_samples}/{dataset_metrics.total_samples}",
                "avg_psnr": dataset_metrics.avg_psnr,
                "avg_ssim": dataset_metrics.avg_ssim,
                "avg_processing_time": dataset_metrics.avg_processing_time
            },
            "output_directory": output_dir,
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Dataset validation error: {e}")
        raise HTTPException(status_code=500, detail=f"Dataset validation failed: {str(e)}")

@app.post("/validation/all-datasets") 
async def validate_all_datasets_endpoint(
    datasets_base_path: str,
    output_dir: Optional[str] = None
):
    """
    Validate all domain datasets in a directory.
    
    - **datasets_base_path**: Base path containing domain subdirectories (art/, medical/, satellite/)
    - **output_dir**: Optional directory to save detailed results
    
    Returns validation results for all found domain datasets.
    """
    try:
        # Check if base path exists
        if not os.path.exists(datasets_base_path):
            raise HTTPException(status_code=400, detail=f"Datasets base path does not exist: {datasets_base_path}")
        
        logger.info(f"Starting validation of all datasets in {datasets_base_path}")
        
        # Run validation for all datasets
        results = validate_all_datasets(
            base_datasets_path=datasets_base_path,
            output_dir=output_dir or "validation_results"
        )
        
        if not results:
            raise HTTPException(status_code=404, detail="No valid datasets found in the specified path")
        
        # Convert results to dict format
        from dataclasses import asdict
        formatted_results = {}
        summary = {}
        
        for domain, metrics in results.items():
            formatted_results[domain] = asdict(metrics)
            summary[domain] = {
                "assessment": metrics.quality_assessment,
                "pass_rate": metrics.overall_pass_rate,
                "samples": f"{metrics.processed_samples}/{metrics.total_samples}",
                "avg_psnr": metrics.avg_psnr,
                "avg_processing_time": metrics.avg_processing_time
            }
        
        # Find best and worst performing domains
        best_domain = max(results.keys(), key=lambda d: results[d].overall_pass_rate)
        worst_domain = min(results.keys(), key=lambda d: results[d].overall_pass_rate)
        
        return {
            "success": True,
            "validation_results": formatted_results,
            "comparative_summary": {
                "domains_validated": list(results.keys()),
                "best_performing": {
                    "domain": best_domain,
                    "pass_rate": results[best_domain].overall_pass_rate,
                    "assessment": results[best_domain].quality_assessment
                },
                "needs_attention": {
                    "domain": worst_domain,
                    "pass_rate": results[worst_domain].overall_pass_rate,
                    "assessment": results[worst_domain].quality_assessment
                },
                "overall_summary": summary
            },
            "output_directory": output_dir or "validation_results",
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"All datasets validation error: {e}")
        raise HTTPException(status_code=500, detail=f"All datasets validation failed: {str(e)}")

@app.get("/validation/status")
async def get_validation_status():
    """
    Get current validation system status and available datasets.
    
    Returns information about the validation system capabilities and dataset structure.
    """
    try:
        return {
            "validation_system": "active",
            "supported_domains": ["medical", "art", "satellite"],
            "metrics_calculated": {
                "enhancement": ["PSNR", "SSIM", "LPIPS", "MSE"],
                "detection": ["Precision", "Recall", "F1-Score", "mAP"],
                "summary": ["BLEU", "ROUGE-L", "Domain Relevance"],
                "system": ["Processing Time", "Memory Usage", "Throughput"]
            },
            "dataset_structure": {
                "expected_directories": [
                    "images/", "ground_truth/", "reference_summaries/", "annotations/"
                ],
                "supported_formats": ["PNG", "JPG", "JPEG", "TIFF", "BMP"],
                "annotation_format": "YOLO (class_id x_center y_center width height)"
            },
            "validation_endpoints": [
                "POST /validation/dataset - Validate single dataset",
                "POST /validation/all-datasets - Validate all domain datasets", 
                "GET /validation/status - Get validation system status"
            ],
            "cli_tools": [
                "scripts/validate_datasets.py single <path> <domain>",
                "scripts/validate_datasets.py all <base_path>",
                "scripts/validate_datasets.py create-sample <path>"
            ],
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting validation status: {e}")
        raise HTTPException(status_code=500, detail=f"Status error: {str(e)}")

@app.get("/report/{image_id}")
async def generate_pdf_report(image_id: int):
    """
    Generate comprehensive PDF report for a processed image.
    
    - **image_id**: Image ID from enhancement response
    
    Returns a PDF file containing detailed analysis of the image processing results,
    including original and enhanced images, metrics analysis, detected objects,
    and technical implementation details.
    """
    try:
        # Get complete image data from database
        image_data = db_manager.get_image_data(image_id)
        
        if not image_data:
            raise HTTPException(status_code=404, detail=f"Image {image_id} not found")
        
        logger.info(f"Generating PDF report for image {image_id}")
        
        # Generate PDF report
        pdf_path = pdf_generator.generate_comprehensive_report(image_id)
        
        if not pdf_path or not os.path.exists(pdf_path):
            raise HTTPException(status_code=500, detail="Failed to generate PDF report")
        
        # Return PDF file as response
        return FileResponse(
            path=pdf_path,
            media_type='application/pdf',
            filename=f"image_{image_id}_analysis_report.pdf",
            headers={
                "Content-Disposition": f"attachment; filename=image_{image_id}_analysis_report.pdf"
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating PDF report: {e}")
        raise HTTPException(status_code=500, detail=f"Report generation error: {str(e)}")

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "timestamp": datetime.now().isoformat()
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """General exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "timestamp": datetime.now().isoformat()
        }
    )

# Startup event
@app.on_event("startup")
async def startup_event():
    """Application startup event."""
    logger.info("Starting High-Resolution Image Generator API")
    logger.info("Initializing AI models and database...")
    
    # Test database connection
    try:
        stats = image_agent.get_processing_stats()
        logger.info("✓ Database connection successful")
        logger.info(f"✓ Models loaded: {stats.get('models_loaded', {})}")
    except Exception as e:
        logger.error(f"✗ Startup error: {e}")

@app.on_event("shutdown") 
async def shutdown_event():
    """Application shutdown event."""
    logger.info("Shutting down High-Resolution Image Generator API")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)