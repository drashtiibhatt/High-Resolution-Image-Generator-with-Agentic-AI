#!/usr/bin/env python3
"""
Dataset metrics validation system for comprehensive quality assessment.

This module provides functionality for validating enhancement, detection, and
summary metrics against reference datasets and ground truth data.
"""

import os
import json
import logging
import io
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta

# Import our metrics components
from src.agent.metrics_agent import MetricsAgent
from src.enhancement.esrgan import ESRGANEnhancer
from src.agent.detect import YOLOv8Detector
from src.agent.summarize import Llama3Summarizer

logger = logging.getLogger(__name__)


@dataclass
class DatasetMetrics:
    """Container for dataset validation metrics."""
    dataset_name: str
    domain: str
    total_samples: int
    processed_samples: int
    failed_samples: int
    
    # Enhancement metrics aggregates
    avg_psnr: float
    avg_ssim: float
    avg_lpips: float
    avg_mse: float
    
    # Detection metrics aggregates
    avg_precision: float
    avg_recall: float
    avg_f1_score: float
    avg_map: float
    
    # Summary metrics aggregates
    avg_bleu_score: float
    avg_rouge_l_score: float
    avg_domain_relevance: float
    
    # System performance
    avg_processing_time: float
    total_processing_time: float
    avg_memory_usage: float
    
    # Validation results
    samples_meeting_thresholds: int
    overall_pass_rate: float
    quality_assessment: str
    
    # Metadata
    timestamp: str
    validation_notes: List[str]


@dataclass
class DatasetSample:
    """Container for individual dataset sample."""
    sample_id: str
    domain: str
    image_path: str
    ground_truth_path: Optional[str] = None
    reference_summary_path: Optional[str] = None
    annotations_path: Optional[str] = None
    metadata: Optional[Dict] = None


class DatasetValidator:
    """Comprehensive dataset validation system."""
    
    def __init__(self):
        """Initialize dataset validator with all necessary components."""
        self.metrics_agent = MetricsAgent()
        self.enhancer = ESRGANEnhancer()
        self.detector = YOLOv8Detector()
        self.summarizer = Llama3Summarizer()
        
        # Validation configuration
        self.validation_config = {
            'max_samples_per_batch': 50,
            'enable_detailed_logging': True,
            'save_failed_samples': True,
            'generate_validation_report': True
        }
        
    def validate_dataset(
        self, 
        dataset_path: str, 
        domain: str,
        max_samples: Optional[int] = None,
        output_dir: Optional[str] = None
    ) -> DatasetMetrics:
        """
        Validate entire dataset against domain-specific metrics.
        
        Args:
            dataset_path: Path to dataset directory
            domain: Target domain ('medical', 'art', 'satellite')
            max_samples: Maximum number of samples to process
            output_dir: Directory to save validation results
            
        Returns:
            DatasetMetrics with comprehensive validation results
        """
        logger.info(f"Starting dataset validation for {dataset_path} in {domain} domain")
        
        # Load dataset samples
        samples = self._load_dataset_samples(dataset_path, domain)
        if max_samples:
            samples = samples[:max_samples]
            
        # Initialize metrics tracking
        all_enhancement_metrics = []
        all_detection_metrics = []
        all_summary_metrics = []
        all_system_metrics = []
        failed_samples = []
        validation_notes = []
        
        total_samples = len(samples)
        processed_samples = 0
        
        logger.info(f"Processing {total_samples} samples...")
        
        for i, sample in enumerate(samples):
            try:
                # Process single sample
                sample_results = self._process_sample(sample)
                
                if sample_results['success']:
                    all_enhancement_metrics.append(sample_results['enhancement_metrics'])
                    all_detection_metrics.append(sample_results['detection_metrics'])
                    all_summary_metrics.append(sample_results['summary_metrics'])
                    all_system_metrics.append(sample_results['system_metrics'])
                    processed_samples += 1
                else:
                    failed_samples.append({
                        'sample_id': sample.sample_id,
                        'error': sample_results.get('error', 'Unknown error'),
                        'stage': sample_results.get('failed_stage', 'Unknown')
                    })
                    validation_notes.append(
                        f"Sample {sample.sample_id} failed at {sample_results.get('failed_stage', 'unknown stage')}"
                    )
                    
                # Log progress every 10 samples
                if (i + 1) % 10 == 0:
                    logger.info(f"Processed {i + 1}/{total_samples} samples")
                    
            except Exception as e:
                logger.error(f"Error processing sample {sample.sample_id}: {e}")
                failed_samples.append({
                    'sample_id': sample.sample_id,
                    'error': str(e),
                    'stage': 'processing'
                })
        
        # Calculate aggregated metrics
        dataset_metrics = self._calculate_dataset_metrics(
            dataset_name=os.path.basename(dataset_path),
            domain=domain,
            total_samples=total_samples,
            processed_samples=processed_samples,
            failed_samples=len(failed_samples),
            all_enhancement_metrics=all_enhancement_metrics,
            all_detection_metrics=all_detection_metrics,
            all_summary_metrics=all_summary_metrics,
            all_system_metrics=all_system_metrics,
            validation_notes=validation_notes
        )
        
        # Save validation results if output directory specified
        if output_dir:
            self._save_validation_results(
                dataset_metrics, failed_samples, output_dir
            )
            
        logger.info(f"Dataset validation completed. Pass rate: {dataset_metrics.overall_pass_rate:.2%}")
        
        return dataset_metrics
    
    def _load_dataset_samples(self, dataset_path: str, domain: str) -> List[DatasetSample]:
        """Load dataset samples from directory structure."""
        samples = []
        dataset_dir = Path(dataset_path)
        
        # Expected structure: dataset_path/images/, dataset_path/ground_truth/, etc.
        images_dir = dataset_dir / "images"
        ground_truth_dir = dataset_dir / "ground_truth"
        summaries_dir = dataset_dir / "reference_summaries"
        annotations_dir = dataset_dir / "annotations"
        
        if not images_dir.exists():
            logger.warning(f"Images directory not found: {images_dir}")
            return samples
            
        # Load images and corresponding files
        for image_path in images_dir.glob("*"):
            if image_path.suffix.lower() in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
                sample_id = image_path.stem
                
                # Find corresponding files
                ground_truth_path = None
                reference_summary_path = None
                annotations_path = None
                
                if ground_truth_dir.exists():
                    gt_candidates = list(ground_truth_dir.glob(f"{sample_id}.*"))
                    ground_truth_path = str(gt_candidates[0]) if gt_candidates else None
                    
                if summaries_dir.exists():
                    summary_candidates = list(summaries_dir.glob(f"{sample_id}.*"))
                    reference_summary_path = str(summary_candidates[0]) if summary_candidates else None
                    
                if annotations_dir.exists():
                    ann_candidates = list(annotations_dir.glob(f"{sample_id}.*"))
                    annotations_path = str(ann_candidates[0]) if ann_candidates else None
                
                sample = DatasetSample(
                    sample_id=sample_id,
                    domain=domain,
                    image_path=str(image_path),
                    ground_truth_path=ground_truth_path,
                    reference_summary_path=reference_summary_path,
                    annotations_path=annotations_path
                )
                samples.append(sample)
        
        logger.info(f"Loaded {len(samples)} samples from {dataset_path}")
        return samples
    
    def _process_sample(self, sample: DatasetSample) -> Dict:
        """Process a single dataset sample through the entire pipeline."""
        try:
            start_time = datetime.now()
            
            # Load original image
            original_image = Image.open(sample.image_path)
            original_np = np.array(original_image)
            
            # 1. Enhancement stage
            try:
                with open(sample.image_path, 'rb') as f:
                    image_bytes = f.read()
                    
                enhanced_bytes, basic_metrics = self.enhancer.enhance_for_domain(
                    image_bytes, sample.domain
                )
                enhanced_image = Image.open(io.BytesIO(enhanced_bytes))
                enhanced_np = np.array(enhanced_image)
                
                # Calculate comprehensive enhancement metrics
                enhancement_metrics = self.metrics_agent.calculate_enhancement_metrics(
                    original_image=original_np,
                    enhanced_image=enhanced_np,
                    domain=sample.domain,
                    processing_time=basic_metrics['processing_time']
                )
                
                # If ground truth available, calculate against reference
                if sample.ground_truth_path:
                    ground_truth = np.array(Image.open(sample.ground_truth_path))
                    reference_metrics = self.enhancer.calculate_comprehensive_metrics(
                        enhanced_np, ground_truth
                    )
                    enhancement_metrics.update({
                        'ref_psnr': reference_metrics.get('psnr'),
                        'ref_ssim': reference_metrics.get('ssim'),
                        'ref_lpips': reference_metrics.get('lpips')
                    })
                    
            except Exception as e:
                return {
                    'success': False,
                    'failed_stage': 'enhancement',
                    'error': str(e)
                }
            
            # 2. Detection stage
            try:
                detection_results = self.detector.detect_objects(enhanced_bytes)
                
                detection_metrics = self.metrics_agent.calculate_detection_metrics(
                    detections=detection_results.get('detections', []),
                    domain=sample.domain,
                    processing_time=detection_results.get('processing_time', 0),
                    ground_truth_path=sample.annotations_path
                )
                
            except Exception as e:
                logger.warning(f"Detection failed for {sample.sample_id}: {e}")
                detection_metrics = {
                    'domain': sample.domain,
                    'num_detections': 0,
                    'processing_time': 0,
                    'precision': 0,
                    'recall': 0,
                    'f1_score': 0
                }
            
            # 3. Summary generation stage
            try:
                summary, summary_metrics = self.summarizer.generate_with_metrics(
                    enhancement_data=enhancement_metrics,
                    detection_data=detection_results.get('detections', []),
                    domain=sample.domain
                )
                
                # If reference summary available, calculate BLEU/ROUGE
                if sample.reference_summary_path:
                    with open(sample.reference_summary_path, 'r') as f:
                        reference_summaries = [f.read().strip()]
                        
                    summary_metrics = self.summarizer.calculate_summary_metrics(
                        generated_summary=summary,
                        reference_summaries=reference_summaries,
                        domain=sample.domain,
                        processing_time=summary_metrics['processing_time']
                    )
                    
            except Exception as e:
                logger.warning(f"Summary generation failed for {sample.sample_id}: {e}")
                summary_metrics = {
                    'domain': sample.domain,
                    'processing_time': 0,
                    'word_count': 0,
                    'domain_relevance': 0
                }
            
            # 4. System metrics
            total_time = (datetime.now() - start_time).total_seconds()
            system_metrics = self.metrics_agent.calculate_system_metrics(
                total_processing_time=total_time,
                api_response_time=0.1,  # Not applicable for validation
                domain=sample.domain
            )
            
            return {
                'success': True,
                'enhancement_metrics': enhancement_metrics,
                'detection_metrics': detection_metrics,
                'summary_metrics': summary_metrics,
                'system_metrics': system_metrics
            }
            
        except Exception as e:
            return {
                'success': False,
                'failed_stage': 'general_processing',
                'error': str(e)
            }
    
    def _calculate_dataset_metrics(
        self,
        dataset_name: str,
        domain: str,
        total_samples: int,
        processed_samples: int,
        failed_samples: int,
        all_enhancement_metrics: List[Dict],
        all_detection_metrics: List[Dict],
        all_summary_metrics: List[Dict],
        all_system_metrics: List[Dict],
        validation_notes: List[str]
    ) -> DatasetMetrics:
        """Calculate aggregated metrics for the entire dataset."""
        
        # Calculate enhancement averages
        if all_enhancement_metrics:
            avg_psnr = np.mean([m.get('psnr', 0) for m in all_enhancement_metrics if m.get('psnr')])
            avg_ssim = np.mean([m.get('ssim', 0) for m in all_enhancement_metrics if m.get('ssim')])
            avg_lpips = np.mean([m.get('lpips', 0) for m in all_enhancement_metrics if m.get('lpips')])
            avg_mse = np.mean([m.get('mse', 0) for m in all_enhancement_metrics if m.get('mse')])
        else:
            avg_psnr = avg_ssim = avg_lpips = avg_mse = 0
            
        # Calculate detection averages
        if all_detection_metrics:
            avg_precision = np.mean([m.get('precision', 0) for m in all_detection_metrics])
            avg_recall = np.mean([m.get('recall', 0) for m in all_detection_metrics])
            avg_f1_score = np.mean([m.get('f1_score', 0) for m in all_detection_metrics])
            avg_map = np.mean([m.get('map', 0) for m in all_detection_metrics if m.get('map')])
        else:
            avg_precision = avg_recall = avg_f1_score = avg_map = 0
            
        # Calculate summary averages
        if all_summary_metrics:
            avg_bleu = np.mean([m.get('bleu_score', 0) for m in all_summary_metrics if m.get('bleu_score')])
            avg_rouge = np.mean([m.get('rouge_l_score', 0) for m in all_summary_metrics if m.get('rouge_l_score')])
            avg_relevance = np.mean([m.get('domain_relevance', 0) for m in all_summary_metrics])
        else:
            avg_bleu = avg_rouge = avg_relevance = 0
            
        # Calculate system performance averages
        if all_system_metrics:
            avg_processing_time = np.mean([m.get('total_processing_time', 0) for m in all_system_metrics])
            total_processing_time = sum([m.get('total_processing_time', 0) for m in all_system_metrics])
            avg_memory_usage = np.mean([m.get('memory_usage_mb', 0) for m in all_system_metrics])
        else:
            avg_processing_time = total_processing_time = avg_memory_usage = 0
            
        # Calculate threshold compliance
        samples_meeting_thresholds = 0
        for enh_metrics in all_enhancement_metrics:
            quality_assessment = enh_metrics.get('quality_assessment', {})
            if isinstance(quality_assessment, dict):
                thresholds_met = sum([
                    quality_assessment.get('psnr_meets_threshold', False),
                    quality_assessment.get('ssim_meets_threshold', False),
                    quality_assessment.get('time_meets_threshold', False)
                ])
                if thresholds_met >= 2:  # At least 2 out of 3 thresholds
                    samples_meeting_thresholds += 1
        
        overall_pass_rate = samples_meeting_thresholds / max(processed_samples, 1)
        
        # Determine overall quality assessment
        if overall_pass_rate >= 0.9:
            quality_assessment = "Excellent"
        elif overall_pass_rate >= 0.8:
            quality_assessment = "Good"
        elif overall_pass_rate >= 0.7:
            quality_assessment = "Fair"
        else:
            quality_assessment = "Needs Improvement"
            
        return DatasetMetrics(
            dataset_name=dataset_name,
            domain=domain,
            total_samples=total_samples,
            processed_samples=processed_samples,
            failed_samples=failed_samples,
            avg_psnr=float(avg_psnr),
            avg_ssim=float(avg_ssim),
            avg_lpips=float(avg_lpips),
            avg_mse=float(avg_mse),
            avg_precision=float(avg_precision),
            avg_recall=float(avg_recall),
            avg_f1_score=float(avg_f1_score),
            avg_map=float(avg_map),
            avg_bleu_score=float(avg_bleu),
            avg_rouge_l_score=float(avg_rouge),
            avg_domain_relevance=float(avg_relevance),
            avg_processing_time=float(avg_processing_time),
            total_processing_time=float(total_processing_time),
            avg_memory_usage=float(avg_memory_usage),
            samples_meeting_thresholds=samples_meeting_thresholds,
            overall_pass_rate=float(overall_pass_rate),
            quality_assessment=quality_assessment,
            timestamp=datetime.now().isoformat(),
            validation_notes=validation_notes
        )
    
    def _save_validation_results(
        self, 
        dataset_metrics: DatasetMetrics,
        failed_samples: List[Dict],
        output_dir: str
    ):
        """Save validation results to files."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save main metrics
        metrics_file = output_path / f"dataset_metrics_{dataset_metrics.domain}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(metrics_file, 'w') as f:
            json.dump(asdict(dataset_metrics), f, indent=2)
            
        # Save failed samples
        if failed_samples:
            failed_file = output_path / f"failed_samples_{dataset_metrics.domain}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(failed_file, 'w') as f:
                json.dump(failed_samples, f, indent=2)
        
        # Generate human-readable report
        report_file = output_path / f"validation_report_{dataset_metrics.domain}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        self._generate_validation_report(dataset_metrics, failed_samples, report_file)
        
        logger.info(f"Validation results saved to {output_path}")
    
    def _generate_validation_report(
        self,
        metrics: DatasetMetrics,
        failed_samples: List[Dict],
        report_file: Path
    ):
        """Generate human-readable validation report."""
        with open(report_file, 'w') as f:
            f.write("Dataset Validation Report\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Dataset: {metrics.dataset_name}\n")
            f.write(f"Domain: {metrics.domain}\n")
            f.write(f"Validation Date: {metrics.timestamp}\n")
            f.write(f"Overall Assessment: {metrics.quality_assessment}\n\n")
            
            f.write("Processing Summary\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total Samples: {metrics.total_samples}\n")
            f.write(f"Successfully Processed: {metrics.processed_samples}\n")
            f.write(f"Failed Samples: {metrics.failed_samples}\n")
            f.write(f"Success Rate: {metrics.processed_samples/max(metrics.total_samples,1):.2%}\n")
            f.write(f"Threshold Pass Rate: {metrics.overall_pass_rate:.2%}\n\n")
            
            f.write("Enhancement Metrics Averages\n")
            f.write("-" * 30 + "\n")
            f.write(f"PSNR: {metrics.avg_psnr:.2f} dB\n")
            f.write(f"SSIM: {metrics.avg_ssim:.4f}\n")
            f.write(f"LPIPS: {metrics.avg_lpips:.4f}\n")
            f.write(f"MSE: {metrics.avg_mse:.2f}\n\n")
            
            f.write("Detection Metrics Averages\n")
            f.write("-" * 28 + "\n")
            f.write(f"Precision: {metrics.avg_precision:.4f}\n")
            f.write(f"Recall: {metrics.avg_recall:.4f}\n")
            f.write(f"F1-Score: {metrics.avg_f1_score:.4f}\n")
            f.write(f"mAP: {metrics.avg_map:.4f}\n\n")
            
            f.write("Summary Quality Averages\n")
            f.write("-" * 25 + "\n")
            f.write(f"BLEU Score: {metrics.avg_bleu_score:.4f}\n")
            f.write(f"ROUGE-L Score: {metrics.avg_rouge_l_score:.4f}\n")
            f.write(f"Domain Relevance: {metrics.avg_domain_relevance:.4f}\n\n")
            
            f.write("Performance Metrics\n")
            f.write("-" * 19 + "\n")
            f.write(f"Average Processing Time: {metrics.avg_processing_time:.2f}s\n")
            f.write(f"Total Processing Time: {metrics.total_processing_time:.2f}s\n")
            f.write(f"Average Memory Usage: {metrics.avg_memory_usage:.1f} MB\n\n")
            
            if failed_samples:
                f.write("Failed Samples\n")
                f.write("-" * 14 + "\n")
                for sample in failed_samples:
                    f.write(f"Sample ID: {sample['sample_id']}\n")
                    f.write(f"  Stage: {sample['stage']}\n")
                    f.write(f"  Error: {sample['error']}\n\n")
            
            if metrics.validation_notes:
                f.write("Validation Notes\n")
                f.write("-" * 16 + "\n")
                for note in metrics.validation_notes:
                    f.write(f"- {note}\n")


def validate_all_datasets(base_datasets_path: str, output_dir: str) -> Dict[str, DatasetMetrics]:
    """
    Validate all domain datasets in the specified directory.
    
    Args:
        base_datasets_path: Path containing domain subdirectories
        output_dir: Directory to save all validation results
        
    Returns:
        Dictionary mapping domain names to their validation metrics
    """
    validator = DatasetValidator()
    results = {}
    
    datasets_path = Path(base_datasets_path)
    
    # Expected domain directories
    domain_dirs = ['art', 'medical', 'satellite']
    
    for domain in domain_dirs:
        domain_path = datasets_path / domain
        if domain_path.exists():
            logger.info(f"Validating {domain} dataset...")
            try:
                metrics = validator.validate_dataset(
                    dataset_path=str(domain_path),
                    domain=domain,
                    output_dir=output_dir
                )
                results[domain] = metrics
                logger.info(f"Completed {domain} validation. Pass rate: {metrics.overall_pass_rate:.2%}")
            except Exception as e:
                logger.error(f"Failed to validate {domain} dataset: {e}")
        else:
            logger.warning(f"Dataset directory not found: {domain_path}")
    
    # Generate comparative report
    if results:
        comparative_report_path = Path(output_dir) / f"comparative_validation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        _generate_comparative_report(results, comparative_report_path)
    
    return results


def _generate_comparative_report(results: Dict[str, DatasetMetrics], report_path: Path):
    """Generate comparative report across all domains."""
    with open(report_path, 'w') as f:
        f.write("Comparative Dataset Validation Report\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("Domain Comparison Summary\n")
        f.write("-" * 25 + "\n")
        
        for domain, metrics in results.items():
            f.write(f"{domain.capitalize()} Domain:\n")
            f.write(f"  Overall Assessment: {metrics.quality_assessment}\n")
            f.write(f"  Pass Rate: {metrics.overall_pass_rate:.2%}\n")
            f.write(f"  Avg PSNR: {metrics.avg_psnr:.2f} dB\n")
            f.write(f"  Avg SSIM: {metrics.avg_ssim:.4f}\n")
            f.write(f"  Processing Time: {metrics.avg_processing_time:.2f}s\n")
            f.write("\n")
        
        # Find best performing domain
        if results:
            best_domain = max(results.keys(), key=lambda d: results[d].overall_pass_rate)
            f.write(f"Best Performing Domain: {best_domain.capitalize()}\n")
            f.write(f"Pass Rate: {results[best_domain].overall_pass_rate:.2%}\n\n")
            
        f.write("Recommendations:\n")
        f.write("-" * 15 + "\n")
        for domain, metrics in results.items():
            if metrics.overall_pass_rate < 0.8:
                f.write(f"- {domain.capitalize()} domain needs improvement (pass rate: {metrics.overall_pass_rate:.2%})\n")
            if metrics.avg_processing_time > 5.0:
                f.write(f"- {domain.capitalize()} domain has high processing times ({metrics.avg_processing_time:.2f}s)\n")


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) > 1:
        datasets_path = sys.argv[1]
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "validation_results"
        
        results = validate_all_datasets(datasets_path, output_dir)
        
        print("\nValidation Results Summary:")
        for domain, metrics in results.items():
            print(f"{domain.capitalize()}: {metrics.overall_pass_rate:.2%} pass rate, {metrics.quality_assessment}")
    else:
        print("Usage: python dataset_metrics.py <datasets_path> [output_dir]")