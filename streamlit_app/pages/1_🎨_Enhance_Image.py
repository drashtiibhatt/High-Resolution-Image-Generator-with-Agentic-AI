"""
Single Image Enhancement Page
Upload and enhance a single image with full AI processing pipeline
"""

import streamlit as st
from PIL import Image
import time
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.custom_css import apply_custom_css
from utils.helpers import (
    load_agent, convert_pil_to_bytes, draw_bounding_boxes,
    show_success_message, show_error_message, initialize_session_state,
    add_to_history, create_comparison_html
)
from utils.validators import validate_image_file, get_image_info
from utils.formatters import (
    format_metric_value, format_file_size, format_dimensions,
    get_quality_status, format_detection_results, get_domain_info
)

# Page configuration
st.set_page_config(
    page_title="Enhance Image - AI Image Enhancement",
    page_icon="🎨",
    layout="wide"
)

# Apply custom CSS
apply_custom_css()

# Initialize session state
initialize_session_state()

# Header
st.title("🎨 AI Image Enhancement")
st.markdown("Upload an image to enhance its quality using advanced AI algorithms")

# Sidebar configuration
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    # Domain selection
    domain = st.selectbox(
        "Select Domain",
        options=['art', 'medical', 'satellite'],
        format_func=lambda x: f"{get_domain_info(x)['icon']} {get_domain_info(x)['name']}",
        help="Choose the domain that best matches your image type"
    )

    # Show domain info
    domain_info = get_domain_info(domain)
    st.info(f"**{domain_info['icon']} {domain_info['name']}**\n\n{domain_info['description']}")

    st.markdown("---")

    # Processing options
    st.markdown("### 🔧 Processing Options")

    show_bboxes = st.checkbox("Show Object Detection Boxes", value=True)
    generate_pdf = st.checkbox("Generate PDF Report", value=False)

    st.markdown("---")

    # File requirements
    with st.expander("📋 File Requirements", expanded=False):
        st.markdown("""
        **Supported Formats:**
        - PNG, JPEG, JPG
        - TIFF, TIF
        - BMP, DICOM

        **File Size:** Max 50 MB
        **Resolution:** 50×50 to 10000×10000 pixels
        """)

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 📤 Upload Image")

    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['png', 'jpg', 'jpeg', 'tiff', 'tif', 'bmp', 'dcm'],
        help="Drag and drop or click to browse"
    )

    if uploaded_file:
        # Validate file
        is_valid, error_message = validate_image_file(uploaded_file)

        if not is_valid:
            show_error_message(error_message)
        else:
            # Load and display original image
            try:
                image = Image.open(uploaded_file)
                image_info = get_image_info(image)

                st.image(image, caption="Original Image", use_container_width=True)

                # Show image info
                st.markdown("#### 📊 Image Information")
                info_col1, info_col2 = st.columns(2)

                with info_col1:
                    st.metric("Resolution", format_dimensions(image_info['width'], image_info['height']))
                    st.metric("Format", image_info['format'] or 'Unknown')

                with info_col2:
                    st.metric("Size", format_file_size(uploaded_file.size))
                    st.metric("Megapixels", f"{image_info['megapixels']:.2f} MP")

            except Exception as e:
                show_error_message(f"Error loading image: {str(e)}")

with col2:
    st.markdown("### ✨ Processing")

    if uploaded_file and is_valid:
        # Process button
        if st.button("🚀 Enhance Image", type="primary", use_container_width=True):
            try:
                # Show processing status
                with st.status("Processing image...", expanded=True) as status:
                    # Load agent
                    st.write("🔧 Loading AI models...")
                    agent = load_agent()

                    # Reset file pointer and read image
                    uploaded_file.seek(0)
                    image = Image.open(uploaded_file)

                    # Convert PIL Image to bytes
                    uploaded_file.seek(0)
                    image_bytes = uploaded_file.read()

                    # Get filename and format
                    filename = uploaded_file.name
                    format_type = image.format if image.format else uploaded_file.name.split('.')[-1].upper()

                    # Start timer
                    start_time = time.time()

                    # Enhancement with all required parameters
                    st.write("🎨 Enhancing image...")
                    result = agent.process_image(
                        image_bytes=image_bytes,
                        filename=filename,
                        domain=domain,
                        format_type=format_type
                    )

                    # Calculate total time
                    total_time = time.time() - start_time
                    if 'enhancement_metrics' in result:
                        result['enhancement_metrics']['total_time'] = total_time
                    else:
                        result['metrics'] = {'total_time': total_time}

                    # Get images from database for display
                    if result.get('success') and result.get('image_id'):
                        st.write("📥 Retrieving images...")
                        image_data = agent.get_image_results(result['image_id'])
                        if image_data and image_data.get('image'):
                            # Images are stored in nested 'image' dict
                            result['original_image'] = image_data['image'].get('original_image')
                            result['enhanced_image'] = image_data['image'].get('enhanced_image')

                            # Update detected objects if available
                            if image_data.get('objects'):
                                result['detected_objects'] = image_data['objects']

                            # Debug: Check what we got
                            if not result.get('enhanced_image'):
                                st.warning(f"⚠️ Enhanced image not in database. Image keys: {list(image_data.get('image', {}).keys())}")
                        else:
                            st.warning("⚠️ Could not retrieve image data from database")

                    # If database retrieval failed, use the original uploaded image
                    if not result.get('original_image'):
                        result['original_image'] = image_bytes

                    status.update(label="✅ Processing complete!", state="complete")

                # Store result in session state
                st.session_state.current_result = result
                add_to_history(result)

                # Show success message
                show_success_message(f"Image enhanced successfully in {total_time:.2f} seconds!")

            except Exception as e:
                show_error_message(f"Error processing image: {str(e)}")
                st.exception(e)
    else:
        st.info("👈 Upload an image to get started")

# Results section
if 'current_result' in st.session_state and st.session_state.current_result:
    result = st.session_state.current_result

    st.markdown("---")
    st.markdown("## 📊 Enhancement Results")

    # Side-by-side comparison
    st.markdown("### 🔄 Image Comparison")

    # Get images from result
    original_img = result.get('original_image')
    enhanced_img = result.get('enhanced_image')

    # Debug: Show what we got
    if not enhanced_img:
        st.warning(f"⚠️ Enhanced image not found in result. Keys available: {list(result.keys())}")

    # Convert bytes to PIL if needed
    if original_img and isinstance(original_img, bytes):
        from utils.helpers import convert_bytes_to_pil
        try:
            original_img = convert_bytes_to_pil(original_img)
        except Exception as e:
            st.error(f"Error converting original image: {e}")
            original_img = None

    if enhanced_img and isinstance(enhanced_img, bytes):
        from utils.helpers import convert_bytes_to_pil
        try:
            enhanced_img = convert_bytes_to_pil(enhanced_img)
        except Exception as e:
            st.error(f"Error converting enhanced image: {e}")
            enhanced_img = None

    # Display images (show what we have)
    comparison_col1, comparison_col2 = st.columns(2)

    with comparison_col1:
        st.markdown("#### Original")
        if original_img:
            st.image(original_img, use_container_width=True)
            if hasattr(original_img, 'size'):
                st.caption(f"Resolution: {format_dimensions(original_img.width, original_img.height)}")
        else:
            st.info("Original image not available")

    with comparison_col2:
        st.markdown("#### Enhanced")
        if enhanced_img:
            st.image(enhanced_img, use_container_width=True)
            if hasattr(enhanced_img, 'size'):
                st.caption(f"Resolution: {format_dimensions(enhanced_img.width, enhanced_img.height)}")
        else:
            st.info("Enhanced image not available. Processing may have failed or images not retrieved from database.")

    # Metrics section
    st.markdown("### 📈 Quality Metrics")

    # Get metrics from the correct key (backend returns 'enhancement_metrics')
    metrics = result.get('enhancement_metrics') or result.get('metrics') or {}

    if metrics:

        # Key metrics in cards
        metric_cols = st.columns(4)

        key_metrics = [
            ('psnr', 'PSNR', '📊'),
            ('ssim', 'SSIM', '🎯'),
            ('lpips', 'LPIPS', '👁️'),
            ('enhancement_time', 'Time', '⏱️')
        ]

        for idx, (metric_key, metric_name, icon) in enumerate(key_metrics):
            if metric_key in metrics:
                value = metrics[metric_key]
                formatted_value = format_metric_value(value, metric_key)
                status, status_icon = get_quality_status(value, metric_key, domain)

                with metric_cols[idx]:
                    st.metric(
                        label=f"{icon} {metric_name}",
                        value=formatted_value,
                        delta=f"{status_icon} {status}"
                    )

        # Detailed metrics in expander
        with st.expander("📋 View All Metrics", expanded=False):
            metrics_col1, metrics_col2 = st.columns(2)

            with metrics_col1:
                st.markdown("**Enhancement Metrics**")
                for key in ['psnr', 'ssim', 'lpips', 'mse', 'enhancement_time']:
                    if key in metrics:
                        st.text(f"{key.upper().replace('_', ' ')}: {format_metric_value(metrics[key], key)}")

            with metrics_col2:
                st.markdown("**Image Properties**")
                for key in ['original_size', 'enhanced_size', 'scale_factor']:
                    if key in metrics:
                        st.text(f"{key.replace('_', ' ').title()}: {metrics[key]}")

    # Object Detection section
    st.markdown("### 🔍 Detected Objects")

    if 'detected_objects' in result and result['detected_objects']:
        objects = result['detected_objects']

        st.success(f"Found {len(objects)} object(s)")

        # Show table
        detection_df = format_detection_results(objects)
        st.dataframe(detection_df, use_container_width=True, hide_index=True)

        # Show image with bounding boxes
        if show_bboxes and enhanced_img:
            st.markdown("#### 📦 Detection Visualization")
            img_with_boxes = draw_bounding_boxes(enhanced_img, objects)
            st.image(img_with_boxes, caption="Enhanced Image with Detected Objects", use_container_width=True)

    else:
        st.info("No objects detected in this image")

    # AI Summary section
    st.markdown("### 📝 AI-Generated Summary")

    if 'summary' in result and result['summary']:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #667eea22 0%, #764ba222 100%);
                    padding: 1.5rem; border-radius: 10px; border-left: 4px solid #667eea;">
            {result['summary']}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("No summary generated")

    # Download section
    st.markdown("### 💾 Download Results")

    download_col1, download_col2, download_col3 = st.columns(3)

    with download_col1:
        if enhanced_img:
            try:
                # Convert to bytes for download (only if not already bytes)
                if isinstance(enhanced_img, bytes):
                    enhanced_bytes = enhanced_img
                else:
                    enhanced_bytes = convert_pil_to_bytes(enhanced_img)

                st.download_button(
                    label="📥 Download Enhanced Image",
                    data=enhanced_bytes,
                    file_name=f"enhanced_{domain}_{int(time.time())}.png",
                    mime="image/png",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Error preparing enhanced image for download: {e}")
        else:
            st.info("Enhanced image not available for download")

    with download_col2:
        if original_img:
            # Convert to bytes for download (only if not already bytes)
            if isinstance(original_img, bytes):
                original_bytes = original_img
            else:
                original_bytes = convert_pil_to_bytes(original_img)

            st.download_button(
                label="📥 Download Original",
                data=original_bytes,
                file_name=f"original_{int(time.time())}.png",
                mime="image/png",
                use_container_width=True
            )

    with download_col3:
        if generate_pdf and 'image_id' in result:
            st.button(
                "📄 Generate PDF Report",
                use_container_width=True,
                on_click=lambda: st.switch_page("pages/5_📄_Reports.py")
            )

# Process another image button
if st.session_state.current_result:
    st.markdown("---")
    if st.button("🔄 Process Another Image", type="secondary"):
        st.session_state.current_result = None
        st.rerun()
