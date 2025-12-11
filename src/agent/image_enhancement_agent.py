"""
Main Image Enhancement Agent Workflow.
Orchestrates the complete pipeline: Enhancement → Detection → Summarization → Query Answering.
"""

import logging
import time
import os
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import io

from ..enhancement.esrgan import enhancer
from ..agent.detect import detector
from ..agent.summarize import summarizer
from ..agent.query import query_agent
from ..agent.metrics_agent import MetricsAgent
from ..storage.database import db_manager
import numpy as np
from PIL import Image

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImageEnhancementAgent:
    """
    Main agent that orchestrates the complete image enhancement workflow.
    
    Workflow:
    1. Store original image in database
    2. Enhance image using ESRGAN
    3. Detect objects using YOLOv8
    4. Generate summary using Llama 3
    5. Set up query context for LangChain
    """
    
    def __init__(self):
        """Initialize the image enhancement agent."""
        self.enhancer = enhancer
        self.detector = detector
        self.summarizer = summarizer
        self.query_agent = query_agent
        self.db_manager = db_manager
        self.metrics_agent = MetricsAgent()
        logger.info("Image Enhancement Agent initialized with comprehensive metrics")
    
    def _get_enhancer_status(self) -> dict:
        """Get detailed enhancer status information."""
        if not hasattr(self.enhancer, 'model_status'):
            # Fallback for old version
            return hasattr(self.enhancer, 'model') and self.enhancer.model is not None
        
        return {
            'model_loaded': self.enhancer.model is not None,
            'status': self.enhancer.model_status,
            'model_name': getattr(self.enhancer, 'model_name', 'Unknown'),
            'device': str(getattr(self.enhancer, 'device', 'Unknown')),
            'error': getattr(self.enhancer, 'model_error', None),
            'functional': self.enhancer.model_status in ['loaded', 'fallback', 'advanced_fallback']
        }
    
    def _save_image_to_file(self, image_data: bytes, image_id: int, filename: str, 
                           image_type: str, is_enhanced: bool = False) -> str:
        """
        Save image data to file system.
        
        Args:
            image_data: Image bytes to save
            image_id: Unique image ID for naming
            filename: Original filename
            image_type: Type suffix ('original' or 'enhanced')
            is_enhanced: Whether this is the enhanced version
            
        Returns:
            File path where image was saved
        """
        try:
            # Create output directories if they don't exist
            base_dir = "outputs/images"
            subdir = "enhanced" if is_enhanced else "original"
            output_dir = os.path.join(base_dir, subdir)
            
            os.makedirs(output_dir, exist_ok=True)
            
            # Generate filename: {image_id}_{original_filename}
            base_name, ext = os.path.splitext(filename)
            if not ext:
                ext = '.jpg'  # Default extension if none provided
            
            safe_filename = f"{image_id:04d}_{base_name}_{image_type}{ext}"
            file_path = os.path.join(output_dir, safe_filename)
            
            # Save image data to file
            with open(file_path, 'wb') as f:
                f.write(image_data)
            
            logger.info(f"Image saved to: {file_path}")
            return file_path
            
        except Exception as e:
            logger.error(f"Error saving image to file: {e}")
            return None
    
    def process_image(self, image_bytes: bytes, filename: str, 
                     domain: str, format_type: str) -> Dict:
        """
        Complete image processing workflow.
        
        Args:
            image_bytes: Original image bytes
            filename: Original filename
            domain: Domain type ('art', 'medical', 'satellite')
            format_type: Image format ('PNG', 'JPEG', 'DICOM', 'TIFF')
            
        Returns:
            Dictionary with complete processing results
        """
        workflow_start_time = time.time()
        
        try:
            logger.info(f"Starting image processing workflow for {domain} image: {filename}")
            
            # Step 1: Store original image
            logger.info("Step 1: Storing original image in database")
            original_size = self._get_image_size(image_bytes)
            
            # First store in database to get image_id, then save to file
            image_id = self.db_manager.store_image(
                filename=filename,
                original_image=image_bytes,
                image_type=domain,
                format_type=format_type,
                original_size=original_size
            )
            
            # Save original image to file system
            original_file_path = self._save_image_to_file(
                image_data=image_bytes,
                image_id=image_id,
                filename=filename,
                image_type="original",
                is_enhanced=False
            )
            
            # Update database with file path
            if original_file_path:
                try:
                    import sqlite3
                    with sqlite3.connect(self.db_manager.db_path) as conn:
                        cursor = conn.cursor()
                        cursor.execute('''
                            UPDATE images SET original_file_path = ? WHERE id = ?
                        ''', (original_file_path, image_id))
                        conn.commit()
                except Exception as e:
                    logger.warning(f"Could not update original file path: {e}")
            
            # Step 2: Enhance image with comprehensive metrics
            logger.info("Step 2: Enhancing image with ESRGAN and calculating metrics")
            enhancement_start_time = time.time()
            
            enhanced_bytes, basic_enhancement_data = self.enhancer.enhance_for_domain(
                image_bytes, domain
            )
            
            enhancement_processing_time = time.time() - enhancement_start_time
            
            # Convert images to numpy arrays for metrics calculation
            original_image = self._bytes_to_numpy(image_bytes)
            enhanced_image = self._bytes_to_numpy(enhanced_bytes)
            
            # Calculate comprehensive enhancement metrics
            enhancement_metrics = self.metrics_agent.calculate_enhancement_metrics(
                original_image=original_image,
                enhanced_image=enhanced_image,
                domain=domain,
                processing_time=enhancement_processing_time
            )
            
            # Save enhanced image to file system
            enhanced_file_path = self._save_image_to_file(
                image_data=enhanced_bytes,
                image_id=image_id,
                filename=filename,
                image_type="enhanced",
                is_enhanced=True
            )
            
            # Update database with enhanced image and file path
            enhanced_size = basic_enhancement_data.get('enhanced_size', 'unknown')
            self.db_manager.update_enhanced_image(
                image_id=image_id,
                enhanced_image=enhanced_bytes,
                enhanced_size=enhanced_size,
                enhanced_file_path=enhanced_file_path
            )
            
            # Step 3: Detect objects with performance metrics
            logger.info("Step 3: Detecting objects with YOLOv8 and calculating metrics")
            detection_start_time = time.time()
            
            detected_objects = self.detector.detect_objects(
                enhanced_bytes, domain, confidence_threshold=0.5
            )
            
            detection_processing_time = time.time() - detection_start_time
            
            # Calculate detection metrics (simplified - would need ground truth for full metrics)
            detection_metrics = self.metrics_agent.calculate_detection_metrics(
                detections=detected_objects,
                ground_truth=None,  # Would need reference data for full accuracy
                domain=domain,
                processing_time=detection_processing_time
            )
            
            # Store detected objects
            if detected_objects:
                self.db_manager.store_detected_objects(image_id, detected_objects)
            
            # Step 4: Generate summary with quality metrics
            logger.info("Step 4: Generating summary with Llama 3 and calculating metrics")
            summary_start_time = time.time()
            
            summary = self.summarizer.generate_domain_specific_summary(
                enhancement_data=enhancement_metrics,
                detection_data=detected_objects,
                domain=domain
            )
            
            summary_processing_time = time.time() - summary_start_time
            
            # Calculate summary quality metrics (without reference summaries for now)
            summary_metrics = self.metrics_agent.calculate_summary_metrics(
                generated_summary=summary,
                reference_summaries=None,  # Would need reference data for BLEU/ROUGE
                domain=domain,
                processing_time=summary_processing_time
            )
            
            # Store summary
            self.db_manager.store_summary(
                image_id=image_id,
                summary_text=summary,
                domain_context=domain
            )
            
            # Step 5: Set up query context
            logger.info("Step 5: Setting up query context")
            self.query_agent.set_context(
                image_id=image_id,
                enhancement_data=enhancement_metrics,
                detection_data=detected_objects,
                summary=summary
            )
            
            # Calculate system metrics
            total_workflow_time = time.time() - workflow_start_time
            
            system_metrics = self.metrics_agent.calculate_system_metrics(
                total_processing_time=total_workflow_time,
                api_response_time=0.0,  # Would be set by API layer
                domain=domain
            )
            
            # Aggregate all metrics
            aggregated_metrics = self.metrics_agent.aggregate_all_metrics(
                enhancement_metrics=enhancement_metrics,
                detection_metrics=detection_metrics,
                summary_metrics=summary_metrics,
                system_metrics=system_metrics
            )
            
            # Store comprehensive metrics in database
            self.db_manager.store_comprehensive_metrics(image_id, aggregated_metrics)
            
            # Compile results
            results = {
                'success': True,
                'image_id': image_id,
                'filename': filename,
                'domain': domain,
                'workflow_time': round(total_workflow_time, 2),
                'original_size': original_size,
                'enhanced_size': enhanced_size,
                'enhancement_metrics': enhancement_metrics,
                'detection_metrics': detection_metrics,
                'summary_metrics': summary_metrics,
                'system_metrics': system_metrics,
                'aggregated_metrics': aggregated_metrics,
                'detected_objects': detected_objects,
                'object_count': len(detected_objects),
                'summary': summary,
                'timestamp': datetime.now().isoformat()
            }
            
            logger.info(f"Image processing workflow completed successfully in {total_workflow_time:.2f} seconds")
            logger.info(f"Enhanced {original_size} → {enhanced_size}, detected {len(detected_objects)} objects")
            
            # Log quality metrics summary
            overall_assessment = aggregated_metrics.get('overall_assessment', {})
            pass_rate = overall_assessment.get('overall_pass_rate', 0)
            logger.info(f"Overall quality pass rate: {pass_rate:.1%} ({overall_assessment.get('thresholds_passed', 0)}/{overall_assessment.get('total_thresholds_checked', 0)} thresholds)")
            
            return results
            
        except Exception as e:
            logger.error(f"Error in image processing workflow: {e}")
            return {
                'success': False,
                'error': str(e),
                'filename': filename,
                'domain': domain,
                'timestamp': datetime.now().isoformat()
            }
    
    def process_batch_images(self, image_data_list: List[Dict]) -> List[Dict]:
        """
        Process multiple images in batch.
        
        Args:
            image_data_list: List of dictionaries containing image_bytes, filename, domain, format_type
            
        Returns:
            List of processing results
        """
        batch_start_time = time.time()
        results = []
        
        logger.info(f"Starting batch processing of {len(image_data_list)} images")
        
        for i, image_data in enumerate(image_data_list, 1):
            logger.info(f"Processing image {i}/{len(image_data_list)}: {image_data['filename']}")
            
            result = self.process_image(
                image_bytes=image_data['image_bytes'],
                filename=image_data['filename'],
                domain=image_data['domain'],
                format_type=image_data['format_type']
            )
            
            results.append(result)
        
        batch_time = time.time() - batch_start_time
        logger.info(f"Batch processing completed in {batch_time:.2f} seconds")
        
        # Add batch statistics
        successful_count = sum(1 for r in results if r.get('success', False))
        batch_summary = {
            'batch_completed': True,
            'total_images': len(image_data_list),
            'successful_count': successful_count,
            'failed_count': len(image_data_list) - successful_count,
            'batch_processing_time': round(batch_time, 2),
            'average_time_per_image': round(batch_time / len(image_data_list), 2)
        }
        
        return {
            'batch_summary': batch_summary,
            'results': results
        }
    
    def query_results(self, query: str, image_id: Optional[int] = None) -> str:
        """
        Answer user query about processing results.
        
        Args:
            query: User query
            image_id: Optional specific image ID
            
        Returns:
            Response to query
        """
        return self.query_agent.answer_query(query, image_id)
    
    def get_image_results(self, image_id: int) -> Optional[Dict]:
        """
        Get complete results for a specific image.
        
        Args:
            image_id: Image ID
            
        Returns:
            Complete image data or None if not found
        """
        return self.db_manager.get_image_data(image_id)
    
    def get_processing_stats(self) -> Dict:
        """Get overall processing statistics with metrics summary."""
        try:
            # Get performance dashboard from metrics agent
            dashboard_data = self.metrics_agent.get_performance_dashboard(days=7)
            
            # Get basic system info
            basic_stats = {
                'agent_status': 'active',
                'models_loaded': {
                    'enhancer': self._get_enhancer_status(),
                    'detector': hasattr(self.detector, 'model') and self.detector.model is not None,
                    'summarizer': hasattr(self.summarizer, 'pipeline') and self.summarizer.pipeline is not None,
                    'metrics_agent': self.metrics_agent.lpips_model is not None
                },
                'database_connected': True
            }
            
            # Combine with dashboard data
            return {
                **basic_stats,
                'performance_dashboard': dashboard_data
            }
            
        except Exception as e:
            logger.error(f"Error getting processing stats: {e}")
            return {'agent_status': 'error', 'error': str(e)}
    
    def _get_image_size(self, image_bytes: bytes) -> str:
        """Get image dimensions as string."""
        try:
            image_pil = Image.open(io.BytesIO(image_bytes))
            width, height = image_pil.size
            return f"{width}x{height}"
        except:
            return "unknown"
    
    def _bytes_to_numpy(self, image_bytes: bytes) -> np.ndarray:
        """Convert image bytes to numpy array for metrics calculation."""
        try:
            image_pil = Image.open(io.BytesIO(image_bytes))
            # Convert to RGB if not already
            if image_pil.mode != 'RGB':
                image_pil = image_pil.convert('RGB')
            return np.array(image_pil)
        except Exception as e:
            logger.error(f"Error converting image bytes to numpy: {e}")
            # Return dummy array if conversion fails
            return np.zeros((64, 64, 3), dtype=np.uint8)
    
    def enhance_only(self, image_bytes: bytes, domain: str) -> Tuple[bytes, Dict]:
        """
        Perform only image enhancement without full workflow.
        
        Args:
            image_bytes: Original image bytes
            domain: Domain type
            
        Returns:
            Tuple of (enhanced_image_bytes, metrics)
        """
        return self.enhancer.enhance_for_domain(image_bytes, domain)
    
    def detect_only(self, image_bytes: bytes, domain: str) -> List[Dict]:
        """
        Perform only object detection.
        
        Args:
            image_bytes: Image bytes
            domain: Domain type
            
        Returns:
            List of detected objects
        """
        return self.detector.detect_objects(image_bytes, domain)
    
    def summarize_only(self, enhancement_data: Dict, detection_data: List[Dict], 
                      domain: str) -> str:
        """
        Generate only summary from provided data.
        
        Args:
            enhancement_data: Enhancement metrics
            detection_data: Detection results
            domain: Domain type
            
        Returns:
            Generated summary
        """
        return self.summarizer.generate_domain_specific_summary(
            enhancement_data, detection_data, domain
        )
    
    def test_workflow(self) -> Dict:
        """Test the complete workflow with comprehensive metrics validation."""
        try:
            # Create test image
            test_image = Image.new('RGB', (64, 64), color='red')
            img_buffer = io.BytesIO()
            test_image.save(img_buffer, format='PNG')
            test_bytes = img_buffer.getvalue()
            
            # Process test image
            result = self.process_image(
                image_bytes=test_bytes,
                filename="test_image.png",
                domain="art",
                format_type="PNG"
            )
            
            # Validate metrics were calculated
            metrics_validation = {
                'enhancement_metrics_present': 'enhancement_metrics' in result,
                'detection_metrics_present': 'detection_metrics' in result,
                'summary_metrics_present': 'summary_metrics' in result,
                'system_metrics_present': 'system_metrics' in result,
                'aggregated_metrics_present': 'aggregated_metrics' in result
            }
            
            # Check if comprehensive metrics were stored
            if result.get('success') and result.get('image_id'):
                image_data = self.db_manager.get_image_data(result['image_id'])
                metrics_validation['metrics_stored_in_db'] = image_data and 'metrics' in image_data and image_data['metrics'] is not None
            
            return {
                'test_status': 'passed' if result.get('success') else 'failed',
                'test_result': result,
                'metrics_validation': metrics_validation
            }
            
        except Exception as e:
            return {
                'test_status': 'failed',
                'error': str(e)
            }


# Global agent instance
image_agent = ImageEnhancementAgent()

# Standalone function for easy imports
def process_image(image_bytes: bytes, filename: str, domain: str, format_type: str) -> Dict:
    """Standalone function to process a single image with comprehensive metrics."""
    return image_agent.process_image(image_bytes, filename, domain, format_type)

def query_results(query: str, image_id: Optional[int] = None) -> str:
    """Standalone function to query results with metrics context."""
    return image_agent.query_results(query, image_id)

def get_metrics_dashboard(days: int = 7) -> Dict:
    """Standalone function to get performance dashboard."""
    return image_agent.metrics_agent.get_performance_dashboard(days)

def calculate_image_metrics(original_bytes: bytes, enhanced_bytes: bytes, domain: str) -> Dict:
    """Standalone function to calculate only image enhancement metrics."""
    original_image = image_agent._bytes_to_numpy(original_bytes)
    enhanced_image = image_agent._bytes_to_numpy(enhanced_bytes)
    return image_agent.metrics_agent.calculate_enhancement_metrics(
        original_image, enhanced_image, domain, 0.0
    )