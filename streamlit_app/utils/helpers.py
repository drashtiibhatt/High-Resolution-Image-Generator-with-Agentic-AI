"""
Helper utilities for the Streamlit app
"""
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import io
import numpy as np
from typing import List, Dict, Any, Optional
import base64


@st.cache_resource
def load_agent():
    """Load and cache the ImageEnhancementAgent"""
    from src.agent.image_enhancement_agent import ImageEnhancementAgent
    return ImageEnhancementAgent()


def convert_pil_to_bytes(image: Image.Image, format: str = 'PNG') -> bytes:
    """Convert PIL Image to bytes"""
    buf = io.BytesIO()
    image.save(buf, format=format)
    buf.seek(0)
    return buf.getvalue()


def convert_bytes_to_pil(image_bytes: bytes) -> Image.Image:
    """Convert bytes to PIL Image"""
    return Image.open(io.BytesIO(image_bytes))


def draw_bounding_boxes(image: Image.Image, objects: List[Dict]) -> Image.Image:
    """Draw bounding boxes on image for detected objects"""
    if not objects:
        return image

    # Create a copy
    img_copy = image.copy()
    draw = ImageDraw.Draw(img_copy)

    # Color palette for different classes
    colors = ['#EF4444', '#F59E0B', '#10B981', '#3B82F6', '#8B5CF6', '#EC4899']

    for idx, obj in enumerate(objects):
        color = colors[idx % len(colors)]

        # Handle both bbox formats: (x, y, width, height) and (x1, y1, x2, y2)
        if 'bbox_x' in obj and 'bbox_y' in obj:
            # Database format: (x, y, width, height)
            x = obj.get('bbox_x', 0)
            y = obj.get('bbox_y', 0)
            w = obj.get('bbox_width', 100)
            h = obj.get('bbox_height', 100)
            bbox = [x, y, x + w, y + h]
        elif 'bbox_x1' in obj and 'bbox_y1' in obj:
            # Direct format: (x1, y1, x2, y2)
            bbox = [
                obj.get('bbox_x1', 0),
                obj.get('bbox_y1', 0),
                obj.get('bbox_x2', 100),
                obj.get('bbox_y2', 100)
            ]
        else:
            bbox = [0, 0, 100, 100]  # Default bbox

        draw.rectangle(bbox, outline=color, width=3)

        # Draw label
        label = f"{obj.get('class_name', 'Unknown')} {obj.get('confidence', 0)*100:.0f}%"

        # Draw label background
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except:
            font = ImageFont.load_default()

        # Get text size using textbbox
        text_bbox = draw.textbbox((bbox[0], bbox[1]), label, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        draw.rectangle(
            [bbox[0], bbox[1] - text_height - 4, bbox[0] + text_width + 8, bbox[1]],
            fill=color
        )
        draw.text((bbox[0] + 4, bbox[1] - text_height - 2), label, fill='white', font=font)

    return img_copy


def create_comparison_html(original_img: Image.Image, enhanced_img: Image.Image) -> str:
    """Create HTML for side-by-side image comparison with slider"""
    # Convert images to base64
    original_bytes = convert_pil_to_bytes(original_img, 'PNG')
    enhanced_bytes = convert_pil_to_bytes(enhanced_img, 'PNG')

    original_b64 = base64.b64encode(original_bytes).decode()
    enhanced_b64 = base64.b64encode(enhanced_bytes).decode()

    html = f"""
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 20px 0;">
        <div style="text-align: center;">
            <h4 style="margin-bottom: 10px;">Original</h4>
            <img src="data:image/png;base64,{original_b64}" style="max-width: 100%; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
            <p style="margin-top: 8px; color: #64748B;">{original_img.width} × {original_img.height}</p>
        </div>
        <div style="text-align: center;">
            <h4 style="margin-bottom: 10px;">Enhanced</h4>
            <img src="data:image/png;base64,{enhanced_b64}" style="max-width: 100%; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
            <p style="margin-top: 8px; color: #64748B;">{enhanced_img.width} × {enhanced_img.height}</p>
        </div>
    </div>
    """
    return html


def show_metrics_cards(metrics: Dict[str, float], domain: str = 'art'):
    """Display metrics in styled cards"""
    from streamlit_app.utils.formatters import format_metric_value, get_quality_status

    # Key metrics to display
    key_metrics = [
        ('psnr', 'PSNR', '📊'),
        ('ssim', 'SSIM', '🎯'),
        ('lpips', 'LPIPS', '👁️'),
        ('enhancement_time', 'Processing Time', '⏱️'),
    ]

    cols = st.columns(len(key_metrics))

    for idx, (metric_key, metric_name, icon) in enumerate(key_metrics):
        if metric_key in metrics:
            value = metrics[metric_key]
            formatted_value = format_metric_value(value, metric_key)

            status, status_icon = get_quality_status(value, metric_key, domain)

            with cols[idx]:
                st.markdown(f"""
                <div style="
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    padding: 20px;
                    border-radius: 10px;
                    color: white;
                    text-align: center;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                ">
                    <div style="font-size: 32px; margin-bottom: 8px;">{icon}</div>
                    <div style="font-size: 14px; opacity: 0.9; margin-bottom: 4px;">{metric_name}</div>
                    <div style="font-size: 24px; font-weight: bold;">{formatted_value}</div>
                    <div style="font-size: 12px; margin-top: 4px;">{status_icon} {status}</div>
                </div>
                """, unsafe_allow_html=True)


def show_success_message(message: str, duration: int = 5):
    """Show success message"""
    st.success(f"✅ {message}")


def show_error_message(message: str):
    """Show error message"""
    st.error(f"❌ {message}")


def show_warning_message(message: str):
    """Show warning message"""
    st.warning(f"⚠️ {message}")


def show_info_message(message: str):
    """Show info message"""
    st.info(f"ℹ️ {message}")


def create_download_link(data: bytes, filename: str, label: str) -> None:
    """Create a download button for data"""
    st.download_button(
        label=label,
        data=data,
        file_name=filename,
        mime='application/octet-stream'
    )


def get_example_queries() -> List[str]:
    """Get list of example queries"""
    return [
        "What objects were detected in the image?",
        "What is the quality improvement achieved?",
        "How long did the processing take?",
        "What is the PSNR value?",
        "What is the SSIM score?",
        "Show me the detected objects with confidence scores",
        "What domain is this image from?",
        "What was the enhancement time?",
        "How much did the image resolution increase?",
        "What is the overall quality assessment?"
    ]


def initialize_session_state():
    """Initialize session state variables"""
    if 'processed_images' not in st.session_state:
        st.session_state.processed_images = []

    if 'current_result' not in st.session_state:
        st.session_state.current_result = None

    if 'query_history' not in st.session_state:
        st.session_state.query_history = []

    if 'batch_results' not in st.session_state:
        st.session_state.batch_results = []


def add_to_history(result: Dict[str, Any]):
    """Add processed image to history"""
    if 'processed_images' not in st.session_state:
        st.session_state.processed_images = []

    st.session_state.processed_images.append(result)

    # Keep only last 50 results
    if len(st.session_state.processed_images) > 50:
        st.session_state.processed_images = st.session_state.processed_images[-50:]
