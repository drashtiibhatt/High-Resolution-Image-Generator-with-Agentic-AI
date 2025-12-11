"""
Utility functions for formatting data in the Streamlit app
"""
import pandas as pd
from datetime import datetime
from typing import Dict, List, Any


def format_metric_value(value: float, metric_type: str) -> str:
    """Format metric value based on type"""
    if metric_type in ['psnr']:
        return f"{value:.2f} dB"
    elif metric_type in ['ssim', 'lpips', 'bleu_score', 'rouge_l_score']:
        return f"{value:.3f}"
    elif metric_type in ['precision', 'recall', 'f1_score', 'map']:
        return f"{value:.2%}"
    elif metric_type.endswith('_time'):
        return f"{value:.2f}s"
    elif metric_type == 'memory_usage_mb':
        return f"{value:.1f} MB"
    elif metric_type == 'confidence':
        return f"{value:.1%}"
    else:
        return f"{value:.2f}"


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def format_dimensions(width: int, height: int) -> str:
    """Format image dimensions"""
    return f"{width} × {height}"


def format_timestamp(timestamp: str) -> str:
    """Format timestamp to readable format"""
    try:
        dt = datetime.fromisoformat(timestamp)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except:
        return timestamp


def calculate_improvement(original: float, enhanced: float, metric_type: str) -> tuple:
    """Calculate improvement percentage and delta"""
    if metric_type in ['lpips']:  # Lower is better
        delta = original - enhanced
        percent = (delta / original * 100) if original != 0 else 0
    else:  # Higher is better
        delta = enhanced - original
        percent = (delta / original * 100) if original != 0 else 0

    return delta, percent


def create_metrics_dataframe(metrics: Dict[str, Any]) -> pd.DataFrame:
    """Create a formatted DataFrame from metrics dictionary"""
    data = []
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            formatted_value = format_metric_value(value, key)
            data.append({
                'Metric': key.replace('_', ' ').title(),
                'Value': formatted_value
            })
    return pd.DataFrame(data)


def get_quality_status(value: float, metric_type: str, domain: str = 'art') -> tuple:
    """Get quality status (excellent/good/poor) and color"""
    thresholds = {
        'art': {
            'psnr': (28, 32),
            'ssim': (0.85, 0.90),
            'lpips': (0.10, 0.08)  # Lower is better
        },
        'medical': {
            'psnr': (35, 40),
            'ssim': (0.95, 0.97),
            'lpips': (0.07, 0.05)
        },
        'satellite': {
            'psnr': (30, 35),
            'ssim': (0.88, 0.92),
            'lpips': (0.09, 0.07)
        }
    }

    if metric_type not in thresholds.get(domain, {}):
        return "Good", "🟡"

    good_threshold, excellent_threshold = thresholds[domain][metric_type]

    if metric_type == 'lpips':  # Lower is better
        if value <= excellent_threshold:
            return "Excellent", "🟢"
        elif value <= good_threshold:
            return "Good", "🟡"
        else:
            return "Poor", "🔴"
    else:  # Higher is better
        if value >= excellent_threshold:
            return "Excellent", "🟢"
        elif value >= good_threshold:
            return "Good", "🟡"
        else:
            return "Poor", "🔴"


def format_detection_results(objects: List[Dict]) -> pd.DataFrame:
    """Format object detection results as DataFrame"""
    if not objects:
        return pd.DataFrame(columns=['Class', 'Confidence', 'Location'])

    data = []
    for obj in objects:
        # Handle both bbox formats: (x, y, width, height) and (x1, y1, x2, y2)
        if 'bbox_x' in obj and 'bbox_y' in obj:
            # Database format: (x, y, width, height)
            x = obj.get('bbox_x', 0)
            y = obj.get('bbox_y', 0)
            w = obj.get('bbox_width', 0)
            h = obj.get('bbox_height', 0)
            location = f"({x}, {y}) → ({x+w}, {y+h})"
        elif 'bbox_x1' in obj and 'bbox_y1' in obj:
            # Direct format: (x1, y1, x2, y2)
            location = f"({obj['bbox_x1']}, {obj['bbox_y1']}) → ({obj['bbox_x2']}, {obj['bbox_y2']})"
        else:
            location = "N/A"

        data.append({
            'Class': obj.get('class_name', 'Unknown').title(),
            'Confidence': f"{obj.get('confidence', 0)*100:.1f}%",
            'Location': location
        })
    return pd.DataFrame(data)


def get_domain_info(domain: str) -> Dict[str, str]:
    """Get domain-specific information"""
    domain_info = {
        'art': {
            'icon': '🎨',
            'name': 'Digital Art',
            'description': 'Optimized for artwork, paintings, and illustrations',
            'color': '#F59E0B'
        },
        'medical': {
            'icon': '🏥',
            'name': 'Medical Imaging',
            'description': 'Optimized for X-rays, MRI, CT scans, and histology',
            'color': '#EF4444'
        },
        'satellite': {
            'icon': '🛰️',
            'name': 'Satellite Imagery',
            'description': 'Optimized for aerial and geographical imagery',
            'color': '#10B981'
        }
    }
    return domain_info.get(domain, domain_info['art'])


def format_processing_stats(stats: Dict) -> str:
    """Format processing statistics as readable text"""
    lines = []
    lines.append(f"**Total Images Processed**: {stats.get('total_images', 0)}")
    lines.append(f"**Average Processing Time**: {stats.get('avg_processing_time', 0):.2f}s")
    lines.append(f"**Success Rate**: {stats.get('success_rate', 0):.1%}")
    lines.append(f"**Total Processing Time**: {stats.get('total_time', 0):.1f}s")
    return "\n".join(lines)
