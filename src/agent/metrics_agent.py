#!/usr/bin/env python3
"""
Metrics Analysis Agent for High-Resolution Image Generator

This agent provides comprehensive quality assessment and performance monitoring
across image enhancement, object detection, and summary generation tasks.
Implements domain-specific thresholds and comparative analysis.
"""

import time
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import torch
from PIL import Image
import psutil
import sqlite3

# Metrics libraries
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import lpips
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

# Setup logging
logger = logging.getLogger(__name__)


@dataclass
class DomainThresholds:
    """Domain-specific metric thresholds and targets."""
    
    # Image Enhancement Thresholds
    psnr_target: float
    ssim_target: float
    lpips_target: float
    mse_target: float
    enhancement_time_limit: float
    
    # Object Detection Thresholds
    precision_target: float
    recall_target: float
    map_target: float
    f1_target: float
    detection_time_limit: float
    false_positive_rate_limit: float
    
    # Summary Generation Thresholds
    bleu_target: float
    rouge_l_target: float
    max_length: int
    domain_relevance_target: float
    generation_time_limit: float
    
    # System Performance Thresholds
    api_uptime_target: float
    throughput_target: int  # images per minute
    response_time_limit: float
    memory_limit_mb: int
    error_rate_limit: float


class MetricsAgent:
    """
    Comprehensive metrics analysis agent for image enhancement system.
    
    Provides quality assessment, performance monitoring, and comparative
    analysis across all processing stages with domain-specific thresholds.
    """
    
    def __init__(self, db_path: str = "image_enhancement.db"):
        """Initialize the metrics agent with database connection and models."""
        self.db_path = db_path
        self.lpips_model = None
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        self.smoothing_function = SmoothingFunction().method4
        
        # Domain-specific thresholds
        self.domain_thresholds = {
            'medical': DomainThresholds(
                # Enhancement thresholds
                psnr_target=35.0, ssim_target=0.95, lpips_target=0.05, 
                mse_target=50.0, enhancement_time_limit=3.0,
                # Detection thresholds
                precision_target=0.95, recall_target=0.9, map_target=0.9,
                f1_target=0.92, detection_time_limit=0.5, false_positive_rate_limit=0.01,
                # Summary thresholds
                bleu_target=0.8, rouge_l_target=0.7, max_length=300,
                domain_relevance_target=0.95, generation_time_limit=1.0,
                # System thresholds
                api_uptime_target=99.99, throughput_target=10, response_time_limit=1.0,
                memory_limit_mb=12288, error_rate_limit=0.001
            ),
            'art': DomainThresholds(
                # Enhancement thresholds
                psnr_target=28.0, ssim_target=0.9, lpips_target=0.1,
                mse_target=100.0, enhancement_time_limit=5.0,
                # Detection thresholds
                precision_target=0.85, recall_target=0.8, map_target=0.7,
                f1_target=0.82, detection_time_limit=1.0, false_positive_rate_limit=0.1,
                # Summary thresholds
                bleu_target=0.5, rouge_l_target=0.5, max_length=100,
                domain_relevance_target=0.85, generation_time_limit=2.0,
                # System thresholds
                api_uptime_target=99.9, throughput_target=15, response_time_limit=2.0,
                memory_limit_mb=6144, error_rate_limit=0.02
            ),
            'satellite': DomainThresholds(
                # Enhancement thresholds
                psnr_target=30.0, ssim_target=0.85, lpips_target=0.15,
                mse_target=150.0, enhancement_time_limit=7.0,
                # Detection thresholds
                precision_target=0.8, recall_target=0.8, map_target=0.75,
                f1_target=0.8, detection_time_limit=2.0, false_positive_rate_limit=0.05,
                # Summary thresholds
                bleu_target=0.6, rouge_l_target=0.6, max_length=150,
                domain_relevance_target=0.9, generation_time_limit=2.0,
                # System thresholds
                api_uptime_target=99.9, throughput_target=50, response_time_limit=3.0,
                memory_limit_mb=16384, error_rate_limit=0.01
            )
        }
        
        self._init_models()
    
    def _init_models(self):
        """Initialize LPIPS model and other metric calculation tools."""
        try:
            # Initialize LPIPS model
            self.lpips_model = lpips.LPIPS(net='alex')
            logger.info("LPIPS model initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize LPIPS model: {e}")
            self.lpips_model = None
    
    def calculate_enhancement_metrics(
        self, 
        original_image: np.ndarray,
        enhanced_image: np.ndarray,
        domain: str,
        processing_time: float
    ) -> Dict[str, Any]:
        """
        Calculate comprehensive enhancement metrics.
        
        Args:
            original_image: Original image as numpy array
            enhanced_image: Enhanced image as numpy array  
            domain: Domain type (medical/art/satellite)
            processing_time: Enhancement processing time in seconds
            
        Returns:
            Dictionary containing all enhancement metrics
        """
        try:
            thresholds = self.domain_thresholds.get(domain, self.domain_thresholds['art'])
            
            # Ensure images have the same dimensions for comparison
            if original_image.shape != enhanced_image.shape:
                # Resize enhanced image to match original for fair comparison
                from PIL import Image as PILImage
                if len(enhanced_image.shape) == 3:
                    # Color image
                    enhanced_pil = PILImage.fromarray(enhanced_image.astype(np.uint8))
                    enhanced_pil = enhanced_pil.resize(
                        (original_image.shape[1], original_image.shape[0]), 
                        PILImage.Resampling.LANCZOS
                    )
                    enhanced_image_resized = np.array(enhanced_pil)
                else:
                    # Grayscale image
                    enhanced_pil = PILImage.fromarray(enhanced_image.astype(np.uint8), mode='L')
                    enhanced_pil = enhanced_pil.resize(
                        (original_image.shape[1], original_image.shape[0]), 
                        PILImage.Resampling.LANCZOS
                    )
                    enhanced_image_resized = np.array(enhanced_pil)
            else:
                enhanced_image_resized = enhanced_image
            
            # Calculate PSNR
            psnr_value = peak_signal_noise_ratio(original_image, enhanced_image_resized)
            
            # Calculate SSIM
            if len(original_image.shape) == 3:
                ssim_value = structural_similarity(
                    original_image, enhanced_image_resized, multichannel=True, channel_axis=2
                )
            else:
                ssim_value = structural_similarity(original_image, enhanced_image_resized)
            
            # Calculate MSE
            mse_value = np.mean((original_image - enhanced_image_resized) ** 2)
            
            # Calculate LPIPS if model available
            lpips_value = None
            if self.lpips_model is not None:
                try:
                    # Convert to torch tensors and normalize (use resized enhanced image)
                    orig_tensor = torch.from_numpy(original_image.transpose(2, 0, 1)).float() / 255.0
                    enh_tensor = torch.from_numpy(enhanced_image_resized.transpose(2, 0, 1)).float() / 255.0
                    
                    # Add batch dimension
                    orig_tensor = orig_tensor.unsqueeze(0)
                    enh_tensor = enh_tensor.unsqueeze(0)
                    
                    # Calculate LPIPS
                    with torch.no_grad():
                        lpips_value = self.lpips_model(orig_tensor, enh_tensor).item()
                except Exception as e:
                    logger.warning(f"LPIPS calculation failed: {e}")
                    lpips_value = None
            
            # Assess quality against thresholds (convert to native Python bool for JSON serialization)
            quality_assessment = {
                'psnr_meets_threshold': bool(psnr_value >= thresholds.psnr_target),
                'ssim_meets_threshold': bool(ssim_value >= thresholds.ssim_target),
                'mse_meets_threshold': bool(mse_value <= thresholds.mse_target),
                'lpips_meets_threshold': bool(lpips_value <= thresholds.lpips_target) if lpips_value is not None else None,
                'time_meets_threshold': bool(processing_time <= thresholds.enhancement_time_limit)
            }
            
            return {
                'domain': domain,
                'psnr': round(psnr_value, 3),
                'ssim': round(ssim_value, 4),
                'mse': round(mse_value, 2),
                'lpips': round(lpips_value, 4) if lpips_value is not None else None,
                'processing_time': round(processing_time, 3),
                'quality_assessment': quality_assessment,
                'thresholds': {
                    'psnr_target': thresholds.psnr_target,
                    'ssim_target': thresholds.ssim_target,
                    'mse_target': thresholds.mse_target,
                    'lpips_target': thresholds.lpips_target,
                    'time_limit': thresholds.enhancement_time_limit
                },
                'overall_quality_score': self._calculate_enhancement_quality_score(
                    psnr_value, ssim_value, mse_value, lpips_value, thresholds
                ),
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Enhancement metrics calculation failed: {e}")
            return {'error': str(e), 'timestamp': datetime.now().isoformat()}
    
    def calculate_detection_metrics(
        self,
        detections: List[Dict[str, Any]],
        ground_truth: Optional[List[Dict[str, Any]]] = None,
        domain: str = 'art',
        processing_time: float = 0.0
    ) -> Dict[str, Any]:
        """
        Calculate object detection performance metrics.
        
        Args:
            detections: List of detection results with bounding boxes and confidence
            ground_truth: Optional ground truth annotations for accuracy calculation
            domain: Domain type (medical/art/satellite)
            processing_time: Detection processing time in seconds
            
        Returns:
            Dictionary containing detection metrics
        """
        try:
            thresholds = self.domain_thresholds.get(domain, self.domain_thresholds['art'])
            
            # Basic detection statistics
            num_detections = len(detections)
            avg_confidence = np.mean([d.get('confidence', 0.0) for d in detections]) if detections else 0.0
            high_confidence_detections = len([d for d in detections if d.get('confidence', 0.0) > 0.8])
            
            # If ground truth is available, calculate precision/recall metrics
            precision, recall, f1_score, map_score, false_positive_rate = None, None, None, None, None
            
            if ground_truth is not None:
                # Calculate precision, recall, F1, mAP, and FPR
                # This is a simplified implementation - in practice, you'd use more sophisticated IoU-based matching
                tp, fp, fn = self._calculate_detection_confusion_matrix(detections, ground_truth)
                
                if tp + fp > 0:
                    precision = tp / (tp + fp)
                if tp + fn > 0:
                    recall = tp / (tp + fn)
                if precision is not None and recall is not None and (precision + recall) > 0:
                    f1_score = 2 * (precision * recall) / (precision + recall)
                
                # Simplified mAP calculation (would need IoU thresholds in practice)
                map_score = precision if precision is not None else 0.0
                
                # False positive rate
                false_positive_rate = fp / (fp + tp) if (fp + tp) > 0 else 0.0
            
            # Quality assessment against thresholds (convert to native Python bool for JSON serialization)
            quality_assessment = {
                'precision_meets_threshold': bool(precision >= thresholds.precision_target) if precision is not None else None,
                'recall_meets_threshold': bool(recall >= thresholds.recall_target) if recall is not None else None,
                'f1_meets_threshold': bool(f1_score >= thresholds.f1_target) if f1_score is not None else None,
                'map_meets_threshold': bool(map_score >= thresholds.map_target) if map_score is not None else None,
                'fpr_meets_threshold': bool(false_positive_rate <= thresholds.false_positive_rate_limit) if false_positive_rate is not None else None,
                'time_meets_threshold': bool(processing_time <= thresholds.detection_time_limit)
            }
            
            return {
                'domain': domain,
                'num_detections': num_detections,
                'avg_confidence': round(avg_confidence, 3),
                'high_confidence_detections': high_confidence_detections,
                'precision': round(precision, 4) if precision is not None else None,
                'recall': round(recall, 4) if recall is not None else None,
                'f1_score': round(f1_score, 4) if f1_score is not None else None,
                'map_score': round(map_score, 4) if map_score is not None else None,
                'false_positive_rate': round(false_positive_rate, 4) if false_positive_rate is not None else None,
                'processing_time': round(processing_time, 3),
                'quality_assessment': quality_assessment,
                'thresholds': {
                    'precision_target': thresholds.precision_target,
                    'recall_target': thresholds.recall_target,
                    'f1_target': thresholds.f1_target,
                    'map_target': thresholds.map_target,
                    'fpr_limit': thresholds.false_positive_rate_limit,
                    'time_limit': thresholds.detection_time_limit
                },
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Detection metrics calculation failed: {e}")
            return {'error': str(e), 'timestamp': datetime.now().isoformat()}
    
    def calculate_summary_metrics(
        self,
        generated_summary: str,
        reference_summaries: Optional[List[str]] = None,
        domain: str = 'art',
        processing_time: float = 0.0
    ) -> Dict[str, Any]:
        """
        Calculate summary generation quality metrics.
        
        Args:
            generated_summary: Generated summary text
            reference_summaries: Optional reference summaries for BLEU/ROUGE calculation
            domain: Domain type (medical/art/satellite)
            processing_time: Summary generation time in seconds
            
        Returns:
            Dictionary containing summary metrics
        """
        try:
            thresholds = self.domain_thresholds.get(domain, self.domain_thresholds['art'])
            
            # Basic summary statistics
            word_count = len(generated_summary.split())
            char_count = len(generated_summary)
            sentence_count = len([s for s in generated_summary.split('.') if s.strip()])
            avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0
            
            # Calculate BLEU and ROUGE-L if reference summaries available
            bleu_score, rouge_l_score = None, None
            
            if reference_summaries:
                try:
                    # BLEU score calculation
                    generated_tokens = generated_summary.split()
                    reference_tokens_list = [ref.split() for ref in reference_summaries]
                    
                    bleu_score = sentence_bleu(
                        reference_tokens_list, 
                        generated_tokens,
                        smoothing_function=self.smoothing_function
                    )
                    
                    # ROUGE-L score calculation
                    rouge_scores = []
                    for ref_summary in reference_summaries:
                        scores = self.rouge_scorer.score(ref_summary, generated_summary)
                        rouge_scores.append(scores['rougeL'].fmeasure)
                    
                    rouge_l_score = np.mean(rouge_scores)
                    
                except Exception as e:
                    logger.warning(f"BLEU/ROUGE calculation failed: {e}")
            
            # Domain relevance calculation (simplified keyword matching)
            domain_relevance = self._calculate_domain_relevance(generated_summary, domain)
            
            # Quality assessment against thresholds (convert to native Python bool for JSON serialization)
            quality_assessment = {
                'bleu_meets_threshold': bool(bleu_score >= thresholds.bleu_target) if bleu_score is not None else None,
                'rouge_meets_threshold': bool(rouge_l_score >= thresholds.rouge_l_target) if rouge_l_score is not None else None,
                'length_meets_threshold': bool(word_count <= thresholds.max_length),
                'relevance_meets_threshold': bool(domain_relevance >= thresholds.domain_relevance_target),
                'time_meets_threshold': bool(processing_time <= thresholds.generation_time_limit)
            }
            
            return {
                'domain': domain,
                'word_count': word_count,
                'char_count': char_count,
                'sentence_count': sentence_count,
                'avg_sentence_length': round(avg_sentence_length, 2),
                'bleu_score': round(bleu_score, 4) if bleu_score is not None else None,
                'rouge_l_score': round(rouge_l_score, 4) if rouge_l_score is not None else None,
                'domain_relevance': round(domain_relevance, 3),
                'processing_time': round(processing_time, 3),
                'quality_assessment': quality_assessment,
                'thresholds': {
                    'bleu_target': thresholds.bleu_target,
                    'rouge_l_target': thresholds.rouge_l_target,
                    'max_length': thresholds.max_length,
                    'relevance_target': thresholds.domain_relevance_target,
                    'time_limit': thresholds.generation_time_limit
                },
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Summary metrics calculation failed: {e}")
            return {'error': str(e), 'timestamp': datetime.now().isoformat()}
    
    def calculate_system_metrics(
        self, 
        total_processing_time: float,
        api_response_time: float = 0.0,
        domain: str = 'art'
    ) -> Dict[str, Any]:
        """
        Calculate system performance metrics.
        
        Args:
            total_processing_time: Total processing time for the request
            api_response_time: API response time
            domain: Domain type for threshold comparison
            
        Returns:
            Dictionary containing system performance metrics
        """
        try:
            thresholds = self.domain_thresholds.get(domain, self.domain_thresholds['art'])
            
            # System resource usage
            memory_usage_mb = psutil.virtual_memory().used / (1024 * 1024)
            cpu_percent = psutil.cpu_percent(interval=1)
            
            # Calculate throughput (simplified - would need request counting in practice)
            estimated_throughput = 60 / total_processing_time if total_processing_time > 0 else 0
            
            # Quality assessment against thresholds (convert to native Python bool for JSON serialization)
            quality_assessment = {
                'response_time_meets_threshold': bool(api_response_time <= thresholds.response_time_limit),
                'memory_meets_threshold': bool(memory_usage_mb <= thresholds.memory_limit_mb),
                'throughput_meets_threshold': bool(estimated_throughput >= thresholds.throughput_target)
            }
            
            return {
                'domain': domain,
                'total_processing_time': round(total_processing_time, 3),
                'api_response_time': round(api_response_time, 3),
                'memory_usage_mb': round(memory_usage_mb, 2),
                'cpu_percent': round(cpu_percent, 2),
                'estimated_throughput': round(estimated_throughput, 2),
                'quality_assessment': quality_assessment,
                'thresholds': {
                    'response_time_limit': thresholds.response_time_limit,
                    'memory_limit_mb': thresholds.memory_limit_mb,
                    'throughput_target': thresholds.throughput_target
                },
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"System metrics calculation failed: {e}")
            return {'error': str(e), 'timestamp': datetime.now().isoformat()}
    
    def aggregate_all_metrics(
        self,
        enhancement_metrics: Dict[str, Any],
        detection_metrics: Dict[str, Any],
        summary_metrics: Dict[str, Any],
        system_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Aggregate metrics from all processing stages.
        
        Args:
            enhancement_metrics: Image enhancement metrics
            detection_metrics: Object detection metrics
            summary_metrics: Summary generation metrics
            system_metrics: System performance metrics
            
        Returns:
            Comprehensive aggregated metrics dictionary
        """
        try:
            # Calculate overall quality scores
            enhancement_quality = enhancement_metrics.get('overall_quality_score', 0.0)
            
            # Count passed thresholds across all stages
            total_thresholds = 0
            passed_thresholds = 0
            
            for metrics in [enhancement_metrics, detection_metrics, summary_metrics, system_metrics]:
                if 'quality_assessment' in metrics:
                    assessment = metrics['quality_assessment']
                    for key, value in assessment.items():
                        if value is not None:
                            total_thresholds += 1
                            if value:
                                passed_thresholds += 1
            
            overall_pass_rate = passed_thresholds / total_thresholds if total_thresholds > 0 else 0.0
            
            # Generate quality summary
            quality_summary = self._generate_quality_summary(
                enhancement_metrics, detection_metrics, summary_metrics, system_metrics
            )
            
            return {
                'aggregated_metrics': {
                    'enhancement': enhancement_metrics,
                    'detection': detection_metrics,
                    'summary': summary_metrics,
                    'system': system_metrics
                },
                'overall_assessment': {
                    'total_thresholds_checked': total_thresholds,
                    'thresholds_passed': passed_thresholds,
                    'overall_pass_rate': round(overall_pass_rate, 3),
                    'enhancement_quality_score': enhancement_quality,
                    'quality_summary': quality_summary
                },
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Metrics aggregation failed: {e}")
            return {'error': str(e), 'timestamp': datetime.now().isoformat()}
    
    def store_metrics(self, image_id: int, aggregated_metrics: Dict[str, Any]) -> bool:
        """
        Store aggregated metrics in the database.
        
        Args:
            image_id: Image ID from the images table
            aggregated_metrics: Aggregated metrics dictionary
            
        Returns:
            Success status
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Extract metrics from aggregated data
            enh = aggregated_metrics['aggregated_metrics']['enhancement']
            det = aggregated_metrics['aggregated_metrics']['detection']
            summ = aggregated_metrics['aggregated_metrics']['summary']
            sys = aggregated_metrics['aggregated_metrics']['system']
            overall = aggregated_metrics['overall_assessment']
            
            cursor.execute("""
                INSERT INTO metrics (
                    image_id, domain,
                    -- Enhancement metrics
                    psnr, ssim, lpips, mse, enhancement_time,
                    -- Detection metrics
                    precision_score, recall_score, map_score, f1_score, 
                    detection_time, false_positive_rate,
                    -- Summary metrics
                    bleu_score, rouge_l_score, summary_length, domain_relevance, generation_time,
                    -- System metrics
                    total_processing_time, memory_usage_mb, api_response_time,
                    -- Overall assessment
                    overall_pass_rate, enhancement_quality_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                image_id, enh.get('domain', 'unknown'),
                # Enhancement
                enh.get('psnr'), enh.get('ssim'), enh.get('lpips'), enh.get('mse'), enh.get('processing_time'),
                # Detection
                det.get('precision'), det.get('recall'), det.get('map_score'), det.get('f1_score'),
                det.get('processing_time'), det.get('false_positive_rate'),
                # Summary
                summ.get('bleu_score'), summ.get('rouge_l_score'), summ.get('word_count'), 
                summ.get('domain_relevance'), summ.get('processing_time'),
                # System
                sys.get('total_processing_time'), sys.get('memory_usage_mb'), sys.get('api_response_time'),
                # Overall
                overall.get('overall_pass_rate'), overall.get('enhancement_quality_score')
            ))
            
            conn.commit()
            conn.close()
            
            logger.info(f"Metrics stored successfully for image {image_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to store metrics: {e}")
            return False
    
    def get_performance_dashboard(self, days: int = 7) -> Dict[str, Any]:
        """
        Generate performance dashboard data.
        
        Args:
            days: Number of days to include in the analysis
            
        Returns:
            Dashboard data dictionary
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Calculate date range
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            # Get metrics for the date range
            cursor.execute("""
                SELECT domain, COUNT(*) as count,
                       AVG(psnr) as avg_psnr, AVG(ssim) as avg_ssim,
                       AVG(precision_score) as avg_precision, AVG(recall_score) as avg_recall,
                       AVG(bleu_score) as avg_bleu, AVG(rouge_l_score) as avg_rouge,
                       AVG(total_processing_time) as avg_processing_time,
                       AVG(overall_pass_rate) as avg_pass_rate
                FROM metrics 
                WHERE created_at >= ? 
                GROUP BY domain
            """, (start_date.isoformat(),))
            
            results = cursor.fetchall()
            conn.close()
            
            # Format dashboard data
            dashboard = {
                'date_range': {
                    'start_date': start_date.isoformat(),
                    'end_date': end_date.isoformat(),
                    'days': days
                },
                'domain_performance': {}
            }
            
            for row in results:
                domain = row[0]
                dashboard['domain_performance'][domain] = {
                    'total_images_processed': row[1],
                    'average_metrics': {
                        'psnr': round(row[2], 2) if row[2] else None,
                        'ssim': round(row[3], 4) if row[3] else None,
                        'precision': round(row[4], 4) if row[4] else None,
                        'recall': round(row[5], 4) if row[5] else None,
                        'bleu_score': round(row[6], 4) if row[6] else None,
                        'rouge_l_score': round(row[7], 4) if row[7] else None,
                        'processing_time': round(row[8], 3) if row[8] else None,
                        'overall_pass_rate': round(row[9], 3) if row[9] else None
                    }
                }
            
            return dashboard
            
        except Exception as e:
            logger.error(f"Dashboard generation failed: {e}")
            return {'error': str(e)}
    
    def _calculate_detection_confusion_matrix(
        self, 
        detections: List[Dict[str, Any]], 
        ground_truth: List[Dict[str, Any]]
    ) -> Tuple[int, int, int]:
        """Calculate TP, FP, FN for detection metrics (simplified implementation)."""
        # This is a simplified implementation
        # In practice, you'd need IoU calculation and proper matching
        tp = min(len(detections), len(ground_truth))  # Simplified
        fp = max(0, len(detections) - len(ground_truth))
        fn = max(0, len(ground_truth) - len(detections))
        return tp, fp, fn
    
    def _calculate_enhancement_quality_score(
        self, 
        psnr: float, 
        ssim: float, 
        mse: float, 
        lpips: Optional[float], 
        thresholds: DomainThresholds
    ) -> float:
        """Calculate overall enhancement quality score (0-1)."""
        score = 0.0
        
        # PSNR contribution (30%)
        psnr_score = min(1.0, psnr / (thresholds.psnr_target * 1.2))
        score += 0.3 * psnr_score
        
        # SSIM contribution (30%)
        ssim_score = min(1.0, ssim / thresholds.ssim_target)
        score += 0.3 * ssim_score
        
        # MSE contribution (20%, inverted)
        mse_score = max(0.0, 1.0 - (mse / (thresholds.mse_target * 2)))
        score += 0.2 * mse_score
        
        # LPIPS contribution (20%, inverted)
        if lpips is not None:
            lpips_score = max(0.0, 1.0 - (lpips / (thresholds.lpips_target * 2)))
            score += 0.2 * lpips_score
        
        return min(1.0, score)
    
    def _calculate_domain_relevance(self, summary: str, domain: str) -> float:
        """Calculate domain relevance based on keyword matching."""
        domain_keywords = {
            'medical': ['medical', 'clinical', 'patient', 'diagnosis', 'treatment', 'scan', 'imaging', 'radiological'],
            'art': ['artistic', 'creative', 'aesthetic', 'visual', 'style', 'composition', 'color', 'design'],
            'satellite': ['satellite', 'geographical', 'terrain', 'mapping', 'geospatial', 'remote sensing', 'earth observation']
        }
        
        keywords = domain_keywords.get(domain, [])
        summary_lower = summary.lower()
        
        matches = sum(1 for keyword in keywords if keyword in summary_lower)
        return matches / len(keywords) if keywords else 0.5
    
    def _generate_quality_summary(
        self, 
        enhancement_metrics: Dict[str, Any],
        detection_metrics: Dict[str, Any], 
        summary_metrics: Dict[str, Any],
        system_metrics: Dict[str, Any]
    ) -> str:
        """Generate human-readable quality summary."""
        summary_parts = []
        
        # Enhancement quality
        if 'quality_assessment' in enhancement_metrics:
            enh_passes = sum(1 for v in enhancement_metrics['quality_assessment'].values() if v is True)
            enh_total = len([v for v in enhancement_metrics['quality_assessment'].values() if v is not None])
            summary_parts.append(f"Enhancement: {enh_passes}/{enh_total} thresholds passed")
        
        # Detection quality
        if 'quality_assessment' in detection_metrics:
            det_passes = sum(1 for v in detection_metrics['quality_assessment'].values() if v is True)
            det_total = len([v for v in detection_metrics['quality_assessment'].values() if v is not None])
            summary_parts.append(f"Detection: {det_passes}/{det_total} thresholds passed")
        
        # Summary quality
        if 'quality_assessment' in summary_metrics:
            summ_passes = sum(1 for v in summary_metrics['quality_assessment'].values() if v is True)
            summ_total = len([v for v in summary_metrics['quality_assessment'].values() if v is not None])
            summary_parts.append(f"Summary: {summ_passes}/{summ_total} thresholds passed")
        
        return "; ".join(summary_parts) if summary_parts else "No quality assessment available"


def main():
    """Test the metrics agent with sample data."""
    agent = MetricsAgent()
    
    # Test with sample data
    sample_original = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    sample_enhanced = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    # Calculate enhancement metrics
    enh_metrics = agent.calculate_enhancement_metrics(
        sample_original, sample_enhanced, 'medical', 2.5
    )
    
    print("Enhancement Metrics:")
    print(json.dumps(enh_metrics, indent=2))


if __name__ == "__main__":
    main()