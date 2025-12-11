#!/usr/bin/env python3
"""
CLI script for comprehensive dataset validation.

This script provides a command-line interface for validating datasets
against the High-Resolution Image Generator system's metrics.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from validation.dataset_metrics import (
    DatasetValidator, 
    validate_all_datasets
)


def setup_logging(verbose: bool = False):
    """Set up logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('validation.log', mode='w')
        ]
    )


def validate_single_dataset(args):
    """Validate a single dataset."""
    validator = DatasetValidator()
    
    print(f"Validating dataset: {args.dataset_path}")
    print(f"Domain: {args.domain}")
    print(f"Max samples: {args.max_samples or 'All'}")
    print("-" * 50)
    
    try:
        metrics = validator.validate_dataset(
            dataset_path=args.dataset_path,
            domain=args.domain,
            max_samples=args.max_samples,
            output_dir=args.output_dir
        )
        
        # Print summary
        print("\nValidation Results:")
        print(f"Dataset: {metrics.dataset_name}")
        print(f"Domain: {metrics.domain}")
        print(f"Overall Assessment: {metrics.quality_assessment}")
        print(f"Pass Rate: {metrics.overall_pass_rate:.2%}")
        print(f"Processed: {metrics.processed_samples}/{metrics.total_samples}")
        print(f"Failed: {metrics.failed_samples}")
        
        print(f"\nEnhancement Metrics:")
        print(f"  Average PSNR: {metrics.avg_psnr:.2f} dB")
        print(f"  Average SSIM: {metrics.avg_ssim:.4f}")
        print(f"  Average LPIPS: {metrics.avg_lpips:.4f}")
        
        print(f"\nDetection Metrics:")
        print(f"  Average Precision: {metrics.avg_precision:.4f}")
        print(f"  Average Recall: {metrics.avg_recall:.4f}")
        print(f"  Average F1-Score: {metrics.avg_f1_score:.4f}")
        
        print(f"\nSummary Metrics:")
        print(f"  Average BLEU: {metrics.avg_bleu_score:.4f}")
        print(f"  Average ROUGE-L: {metrics.avg_rouge_l_score:.4f}")
        print(f"  Average Relevance: {metrics.avg_domain_relevance:.4f}")
        
        print(f"\nPerformance:")
        print(f"  Average Processing Time: {metrics.avg_processing_time:.2f}s")
        print(f"  Average Memory Usage: {metrics.avg_memory_usage:.1f} MB")
        
        if args.output_dir:
            print(f"\nDetailed results saved to: {args.output_dir}")
            
    except Exception as e:
        print(f"Validation failed: {e}")
        sys.exit(1)


def validate_all_domains(args):
    """Validate all domain datasets."""
    print(f"Validating all datasets in: {args.datasets_path}")
    print(f"Output directory: {args.output_dir}")
    print("-" * 50)
    
    try:
        results = validate_all_datasets(
            base_datasets_path=args.datasets_path,
            output_dir=args.output_dir
        )
        
        if not results:
            print("No datasets found or validation failed")
            sys.exit(1)
        
        # Print comparative summary
        print("\nComparative Validation Results:")
        print("=" * 50)
        
        for domain, metrics in results.items():
            print(f"\n{domain.capitalize()} Domain:")
            print(f"  Overall Assessment: {metrics.quality_assessment}")
            print(f"  Pass Rate: {metrics.overall_pass_rate:.2%}")
            print(f"  Avg PSNR: {metrics.avg_psnr:.2f} dB")
            print(f"  Avg SSIM: {metrics.avg_ssim:.4f}")
            print(f"  Avg Processing Time: {metrics.avg_processing_time:.2f}s")
            print(f"  Processed: {metrics.processed_samples}/{metrics.total_samples}")
        
        # Find best and worst performing domains
        best_domain = max(results.keys(), key=lambda d: results[d].overall_pass_rate)
        worst_domain = min(results.keys(), key=lambda d: results[d].overall_pass_rate)
        
        print(f"\nBest Performing: {best_domain.capitalize()} ({results[best_domain].overall_pass_rate:.2%})")
        print(f"Needs Attention: {worst_domain.capitalize()} ({results[worst_domain].overall_pass_rate:.2%})")
        
        print(f"\nDetailed results saved to: {args.output_dir}")
        
    except Exception as e:
        print(f"Validation failed: {e}")
        sys.exit(1)


def create_sample_dataset(args):
    """Create a sample dataset structure for testing."""
    base_path = Path(args.path)
    
    print(f"Creating sample dataset structure at: {base_path}")
    
    for domain in ['art', 'medical', 'satellite']:
        domain_path = base_path / domain
        
        # Create directory structure
        (domain_path / 'images').mkdir(parents=True, exist_ok=True)
        (domain_path / 'ground_truth').mkdir(parents=True, exist_ok=True)
        (domain_path / 'reference_summaries').mkdir(parents=True, exist_ok=True)
        (domain_path / 'annotations').mkdir(parents=True, exist_ok=True)
        
        # Create a README file
        readme_path = domain_path / 'README.md'
        with open(readme_path, 'w') as f:
            f.write(f"# {domain.capitalize()} Domain Dataset\n\n")
            f.write("Dataset structure:\n")
            f.write("- `images/`: Original low-resolution images\n")
            f.write("- `ground_truth/`: High-resolution reference images\n")
            f.write("- `reference_summaries/`: Human-written reference summaries\n")
            f.write("- `annotations/`: Object detection ground truth annotations (YOLO format)\n\n")
            f.write("Image formats supported: PNG, JPG, JPEG, TIFF, BMP\n")
            f.write("Annotation format: YOLO (class_id x_center y_center width height)\n")
    
    print("Sample dataset structure created successfully!")
    print("\nTo use the validation system:")
    print("1. Place your images in the respective images/ directories")
    print("2. Add ground truth files with matching names")
    print("3. Run validation with appropriate commands")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Dataset validation for High-Resolution Image Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Single dataset validation
    single_parser = subparsers.add_parser(
        'single',
        help='Validate a single dataset'
    )
    single_parser.add_argument(
        'dataset_path',
        help='Path to dataset directory'
    )
    single_parser.add_argument(
        'domain',
        choices=['medical', 'art', 'satellite'],
        help='Domain type for validation'
    )
    single_parser.add_argument(
        '-o', '--output-dir',
        default='validation_results',
        help='Output directory for results (default: validation_results)'
    )
    single_parser.add_argument(
        '-n', '--max-samples',
        type=int,
        help='Maximum number of samples to process'
    )
    
    # All datasets validation
    all_parser = subparsers.add_parser(
        'all',
        help='Validate all domain datasets'
    )
    all_parser.add_argument(
        'datasets_path',
        help='Base path containing domain subdirectories'
    )
    all_parser.add_argument(
        '-o', '--output-dir',
        default='validation_results',
        help='Output directory for results (default: validation_results)'
    )
    
    # Create sample dataset
    create_parser = subparsers.add_parser(
        'create-sample',
        help='Create sample dataset directory structure'
    )
    create_parser.add_argument(
        'path',
        help='Path where to create the sample dataset structure'
    )
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Set up logging
    setup_logging(args.verbose)
    
    # Execute command
    if args.command == 'single':
        validate_single_dataset(args)
    elif args.command == 'all':
        validate_all_domains(args)
    elif args.command == 'create-sample':
        create_sample_dataset(args)


if __name__ == '__main__':
    main()