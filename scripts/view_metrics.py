#!/usr/bin/env python3
"""
Comprehensive Metrics Viewer for Image Enhancement System
Displays detailed metrics including MSE, PSNR, dimensions, and file sizes in a formatted table.
"""

import sys
import os
import argparse
import requests
import json
from datetime import datetime

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.storage.database import db_manager

def format_bytes(bytes_value):
    """Convert bytes to human readable format."""
    if bytes_value == 0:
        return "0 B"
    
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_value < 1024.0:
            return f"{bytes_value:.2f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.2f} TB"

def print_separator():
    """Print a separator line."""
    print("=" * 80)

def print_metrics_table(image_id, api_url="http://localhost:8000"):
    """Print comprehensive metrics table for an image."""
    try:
        # Try to get metrics from API first
        try:
            response = requests.get(f"{api_url}/metrics/{image_id}")
            if response.status_code == 200:
                data = response.json()
                metrics = data['comprehensive_metrics']
                raw_metrics = data['raw_metrics']
            else:
                raise requests.RequestException("API not available")
        except:
            # Fallback to database direct access
            image_data = db_manager.get_image_data(image_id)
            if not image_data or not image_data['metrics']:
                print(f"❌ No metrics found for image {image_id}")
                return False
            
            raw_metrics = image_data['metrics']
            metrics = format_metrics_from_raw(image_data, raw_metrics)
        
        # Print header
        print_separator()
        print(f"🎯 IMAGE ENHANCEMENT METRICS REPORT")
        print_separator()
        print(f"Image ID: {image_id}")
        print(f"Filename: {metrics['image_info']['filename']}")
        print(f"Domain: {metrics['image_info']['domain']}")
        print(f"Model Used: {metrics['image_info']['model_used']}")
        print(f"Processing Time: {metrics['image_info']['processing_time']}")
        print(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print_separator()
        
        # Image Dimensions and File Sizes Table
        print("📐 DIMENSIONS & FILE SIZES")
        print_separator()
        print(f"{'Metric':<25} {'Original':<20} {'Enhanced':<20} {'Improvement':<15}")
        print("-" * 80)
        
        original = metrics['dimensions_and_size']['original']
        enhanced = metrics['dimensions_and_size']['enhanced']
        improvements = metrics['dimensions_and_size']['improvements']
        
        print(f"{'Dimensions (W×H)':<25} {original['dimensions']:<20} {enhanced['dimensions']:<20} {improvements['scale_factor_area']}")
        print(f"{'Width (pixels)':<25} {original['width']:<20} {enhanced['width']:<20} {improvements['scale_factor_width']}")
        print(f"{'Height (pixels)':<25} {original['height']:<20} {enhanced['height']:<20} {improvements['scale_factor_height']}")
        print(f"{'Total Pixels':<25} {original['pixels']:,}<20 {enhanced['pixels']:,}<20 {improvements['resolution_improvement']}")
        print(f"{'File Size (KB)':<25} {original['file_size_kb']:<20} {enhanced['file_size_kb']:<20} {improvements['file_size_increase']}")
        print(f"{'File Size (Bytes)':<25} {original['file_size_bytes']:,}<20 {enhanced['file_size_bytes']:,}<20 {improvements['file_size_difference_bytes']}")
        print(f"{'Pixels Added':<25} {'-':<20} {'-':<20} {improvements['pixels_added']:,}")
        
        print_separator()
        
        # Quality Metrics Table
        print("🎯 QUALITY METRICS")
        print_separator()
        print(f"{'Metric':<15} {'Value':<15} {'Unit':<20} {'Target':<25}")
        print("-" * 75)
        
        quality = metrics['quality_metrics']
        for metric_name, metric_data in quality.items():
            status = "✅" if is_metric_good(metric_name, metric_data['value']) else "⚠️"
            print(f"{metric_name.upper():<15} {metric_data['value']:<15.4f} {metric_data['unit']:<20} {metric_data['target']:<25} {status}")
        
        print_separator()
        
        # Performance Metrics
        print("⚡ PERFORMANCE METRICS")
        print_separator()
        performance = metrics['performance']
        for metric_name, value in performance.items():
            print(f"{metric_name.replace('_', ' ').title():<30}: {value}")
        
        print_separator()
        
        # Detection and Summary Metrics
        if any(metrics['detection_metrics'].values()):
            print("🔍 OBJECT DETECTION METRICS")
            print_separator()
            detection = metrics['detection_metrics']
            for metric_name, value in detection.items():
                if value:
                    print(f"{metric_name.replace('_', ' ').title():<30}: {value:.4f}")
            print_separator()
        
        if any(metrics['summary_quality'].values()):
            print("📝 SUMMARY QUALITY METRICS")
            print_separator()
            summary = metrics['summary_quality']
            for metric_name, value in summary.items():
                if value:
                    print(f"{metric_name.replace('_', ' ').title():<30}: {value:.4f}")
            print_separator()
        
        return True
        
    except Exception as e:
        print(f"❌ Error retrieving metrics: {e}")
        return False

def format_metrics_from_raw(image_data, raw_metrics):
    """Format raw metrics into comprehensive display format."""
    return {
        "image_info": {
            "filename": image_data['image']['filename'],
            "domain": raw_metrics.get('domain', 'Unknown'),
            "model_used": raw_metrics.get('model_used', 'Unknown'),
            "processing_time": f"{raw_metrics.get('processing_time', 0):.3f} seconds"
        },
        "dimensions_and_size": {
            "original": {
                "dimensions": raw_metrics.get('original_dimensions', 'Unknown'),
                "width": raw_metrics.get('original_width', 0),
                "height": raw_metrics.get('original_height', 0),
                "pixels": raw_metrics.get('original_pixels', 0),
                "file_size_bytes": raw_metrics.get('original_file_size_bytes', 0),
                "file_size_kb": raw_metrics.get('original_file_size_kb', 0)
            },
            "enhanced": {
                "dimensions": raw_metrics.get('enhanced_dimensions', 'Unknown'),
                "width": raw_metrics.get('enhanced_width', 0),
                "height": raw_metrics.get('enhanced_height', 0),
                "pixels": raw_metrics.get('enhanced_pixels', 0),
                "file_size_bytes": raw_metrics.get('enhanced_file_size_bytes', 0),
                "file_size_kb": raw_metrics.get('enhanced_file_size_kb', 0)
            },
            "improvements": {
                "scale_factor_width": f"{raw_metrics.get('scale_factor_width', 0)}x",
                "scale_factor_height": f"{raw_metrics.get('scale_factor_height', 0)}x",
                "scale_factor_area": f"{raw_metrics.get('scale_factor_area', 0)}x",
                "resolution_improvement": raw_metrics.get('resolution_improvement', '0%'),
                "pixels_added": raw_metrics.get('pixels_added', 0),
                "file_size_increase": f"{raw_metrics.get('file_size_increase', 0)}x",
                "file_size_difference_kb": f"+{raw_metrics.get('file_size_difference_kb', 0)} KB",
                "file_size_difference_bytes": f"+{raw_metrics.get('file_size_difference_bytes', 0)} bytes"
            }
        },
        "quality_metrics": {
            "psnr": {
                "value": raw_metrics.get('psnr', 0),
                "unit": "dB",
                "target": "≥35 dB"
            },
            "ssim": {
                "value": raw_metrics.get('ssim', 0),
                "unit": "ratio",
                "target": "≥0.92"
            },
            "mse": {
                "value": raw_metrics.get('mse', 0),
                "unit": "error",
                "target": "≤100"
            },
            "lpips": {
                "value": raw_metrics.get('lpips', 0),
                "unit": "distance",
                "target": "≤0.10"
            }
        },
        "detection_metrics": {
            "precision_score": raw_metrics.get('precision_score', 0),
            "recall_score": raw_metrics.get('recall_score', 0),
            "f1_score": raw_metrics.get('f1_score', 0),
            "objects_detected": raw_metrics.get('objects_detected', 0)
        },
        "summary_quality": {
            "bleu_score": raw_metrics.get('bleu_score', 0),
            "rouge_l_score": raw_metrics.get('rouge_l_score', 0),
            "summary_length": raw_metrics.get('summary_length', 0)
        },
        "performance": {
            "enhancement_time": f"{raw_metrics.get('enhancement_time', 0):.3f} seconds",
            "detection_time": f"{raw_metrics.get('detection_time', 0):.3f} seconds",
            "summarization_time": f"{raw_metrics.get('summarization_time', 0):.3f} seconds",
            "total_processing_time": f"{raw_metrics.get('total_processing_time', 0):.3f} seconds",
            "overall_pass_rate": f"{raw_metrics.get('overall_pass_rate', 0):.2%}"
        }
    }

def is_metric_good(metric_name, value):
    """Determine if a metric value meets quality thresholds."""
    thresholds = {
        'psnr': lambda x: x >= 35,
        'ssim': lambda x: x >= 0.92,
        'mse': lambda x: x <= 100,
        'lpips': lambda x: x <= 0.10
    }
    
    return thresholds.get(metric_name, lambda x: True)(value)

def list_recent_images():
    """List recent processed images."""
    try:
        images = db_manager.get_recent_images(limit=10)
        if not images:
            print("No processed images found.")
            return
        
        print("📋 RECENT PROCESSED IMAGES")
        print_separator()
        print(f"{'ID':<5} {'Filename':<30} {'Domain':<10} {'Processing Time':<15} {'Status':<10}")
        print("-" * 80)
        
        for img in images:
            status = "✅ Complete" if img.get('processing_timestamp') else "⏳ Processing"
            print(f"{img['id']:<5} {img['filename'][:28]:<30} {img.get('image_type', 'N/A'):<10} {img.get('processing_timestamp', 'N/A'):<15} {status:<10}")
        
        print_separator()
        print(f"Total images: {len(images)}")
        print("Use: python scripts/view_metrics.py <image_id> to view detailed metrics")
        
    except Exception as e:
        print(f"❌ Error listing images: {e}")

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='View comprehensive image enhancement metrics')
    parser.add_argument('image_id', nargs='?', type=int, help='Image ID to display metrics for')
    parser.add_argument('--list', '-l', action='store_true', help='List recent processed images')
    parser.add_argument('--api-url', default='http://localhost:8000', help='API base URL')
    
    args = parser.parse_args()
    
    if args.list:
        list_recent_images()
    elif args.image_id:
        success = print_metrics_table(args.image_id, args.api_url)
        if not success:
            sys.exit(1)
    else:
        print("Usage:")
        print("  python scripts/view_metrics.py <image_id>     # View metrics for specific image")
        print("  python scripts/view_metrics.py --list        # List recent processed images")
        print("  python scripts/view_metrics.py --help        # Show this help")

if __name__ == "__main__":
    main()