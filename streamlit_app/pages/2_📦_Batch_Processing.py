"""
Batch Processing Page
Process multiple images simultaneously with progress tracking
"""

import streamlit as st
from PIL import Image
import time
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.custom_css import apply_custom_css
from utils.helpers import (
    load_agent, convert_pil_to_bytes, show_success_message,
    show_error_message, initialize_session_state
)
from utils.validators import validate_batch_files
from utils.formatters import get_domain_info, format_metric_value, format_file_size

# Page configuration
st.set_page_config(
    page_title="Batch Processing - AI Image Enhancement",
    page_icon="📦",
    layout="wide"
)

apply_custom_css()
initialize_session_state()

# Header
st.title("📦 Batch Image Processing")
st.markdown("Process multiple images simultaneously with real-time progress tracking")

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    domain = st.selectbox(
        "Select Domain",
        options=['art', 'medical', 'satellite'],
        format_func=lambda x: f"{get_domain_info(x)['icon']} {get_domain_info(x)['name']}"
    )

    domain_info = get_domain_info(domain)
    st.info(f"**{domain_info['icon']} {domain_info['name']}**\n\n{domain_info['description']}")

    st.markdown("---")
    st.markdown("### 📊 Batch Limits")
    st.metric("Max Batch Size", "100 images")
    st.metric("Max File Size", "50 MB per image")

# File uploader
st.markdown("### 📤 Upload Images")
uploaded_files = st.file_uploader(
    "Choose multiple image files",
    type=['png', 'jpg', 'jpeg', 'tiff', 'tif', 'bmp'],
    accept_multiple_files=True,
    help="Upload up to 100 images"
)

if uploaded_files:
    # Validate files
    is_valid, error_message, valid_files = validate_batch_files(uploaded_files, max_batch_size=100)

    if error_message and not is_valid:
        show_error_message(error_message)
    elif error_message:
        st.warning(error_message)

    if valid_files:
        st.success(f"✅ {len(valid_files)} valid image(s) ready for processing")

        # Preview thumbnails
        st.markdown("### 🖼️ Preview")
        preview_cols = st.columns(min(5, len(valid_files)))

        for idx, file in enumerate(valid_files[:5]):
            with preview_cols[idx]:
                image = Image.open(file)
                st.image(image, caption=file.name[:20], use_container_width=True)

        if len(valid_files) > 5:
            st.info(f"... and {len(valid_files) - 5} more images")

        # Process button
        st.markdown("---")
        if st.button("🚀 Process Batch", type="primary", use_container_width=True):
            agent = load_agent()

            # Progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()
            results_container = st.container()

            batch_results = []
            start_time = time.time()

            # Process each image
            for idx, file in enumerate(valid_files):
                status_text.text(f"Processing {idx + 1}/{len(valid_files)}: {file.name}...")

                try:
                    # Read image and convert to bytes
                    file.seek(0)
                    image = Image.open(file)
                    file.seek(0)
                    image_bytes = file.read()

                    # Get filename and format
                    filename = file.name
                    format_type = image.format if image.format else file.name.split('.')[-1].upper()

                    # Process image with all required parameters
                    result = agent.process_image(
                        image_bytes=image_bytes,
                        filename=filename,
                        domain=domain,
                        format_type=format_type
                    )

                    # Get images from database for display
                    if result.get('success') and result.get('image_id'):
                        image_data = agent.get_image_results(result['image_id'])
                        if image_data and image_data.get('image'):
                            # Images are stored in nested 'image' dict
                            result['enhanced_image'] = image_data['image'].get('enhanced_image')
                            result['original_image'] = image_data['image'].get('original_image')

                            # Update detected objects if available
                            if image_data.get('objects'):
                                result['detected_objects'] = image_data['objects']

                    result['filename'] = file.name
                    result['status'] = 'success'
                    batch_results.append(result)

                except Exception as e:
                    batch_results.append({
                        'filename': file.name,
                        'status': 'error',
                        'error': str(e)
                    })

                # Update progress
                progress_bar.progress((idx + 1) / len(valid_files))

            total_time = time.time() - start_time

            # Complete
            status_text.empty()
            progress_bar.empty()

            # Store results
            st.session_state.batch_results = batch_results

            # Show summary
            successful = len([r for r in batch_results if r['status'] == 'success'])
            failed = len(batch_results) - successful

            show_success_message(
                f"Batch processing complete! {successful} successful, {failed} failed in {total_time:.2f}s"
            )

# Display results
if 'batch_results' in st.session_state and st.session_state.batch_results:
    results = st.session_state.batch_results

    st.markdown("---")
    st.markdown("## 📊 Batch Results")

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)

    successful = len([r for r in results if r['status'] == 'success'])
    failed = len(results) - successful
    # Get enhancement_time from either 'enhancement_metrics' or 'metrics'
    avg_time = sum([
        (r.get('enhancement_metrics', {}) or r.get('metrics', {})).get('enhancement_time', 0)
        for r in results if r['status'] == 'success'
    ]) / max(successful, 1)

    with col1:
        st.metric("Total Processed", len(results))
    with col2:
        st.metric("Successful", successful, delta="✅")
    with col3:
        st.metric("Failed", failed, delta="❌" if failed > 0 else None)
    with col4:
        st.metric("Avg Time", f"{avg_time:.2f}s")

    # Results gallery
    st.markdown("### 🖼️ Results Gallery")

    # Filter options
    filter_option = st.radio(
        "Filter",
        options=['All', 'Successful', 'Failed'],
        horizontal=True
    )

    # Filter results
    filtered_results = results
    if filter_option == 'Successful':
        filtered_results = [r for r in results if r['status'] == 'success']
    elif filter_option == 'Failed':
        filtered_results = [r for r in results if r['status'] == 'error']

    # Display in grid
    cols_per_row = 3
    for i in range(0, len(filtered_results), cols_per_row):
        cols = st.columns(cols_per_row)

        for j, result in enumerate(filtered_results[i:i + cols_per_row]):
            with cols[j]:
                with st.container():
                    st.markdown(f"**{result.get('filename', 'Unknown')}**")

                    if result['status'] == 'success':
                        # Show enhanced image
                        if 'enhanced_image' in result:
                            enhanced_img = result['enhanced_image']
                            if isinstance(enhanced_img, bytes):
                                from utils.helpers import convert_bytes_to_pil
                                enhanced_img = convert_bytes_to_pil(enhanced_img)
                            st.image(enhanced_img, use_container_width=True)

                        # Show metrics (check both 'enhancement_metrics' and 'metrics')
                        metrics = result.get('enhancement_metrics') or result.get('metrics')
                        if metrics:
                            if 'psnr' in metrics:
                                st.caption(f"PSNR: {format_metric_value(metrics['psnr'], 'psnr')}")
                            if 'enhancement_time' in metrics:
                                st.caption(f"Time: {format_metric_value(metrics['enhancement_time'], 'enhancement_time')}")

                        # Download button
                        if 'enhanced_image' in result:
                            # Convert to bytes for download (only if not already bytes)
                            enhanced_data = result['enhanced_image']
                            if isinstance(enhanced_data, bytes):
                                enhanced_bytes = enhanced_data
                            else:
                                enhanced_bytes = convert_pil_to_bytes(enhanced_img)

                            st.download_button(
                                "📥 Download",
                                data=enhanced_bytes,
                                file_name=f"enhanced_{result.get('filename', 'image.png')}",
                                mime="image/png",
                                key=f"download_{i}_{j}"
                            )
                    else:
                        st.error(f"❌ Error: {result.get('error', 'Unknown error')}")

    # Bulk download
    st.markdown("---")
    if st.button("📥 Download All Enhanced Images"):
        st.info("Bulk download feature coming soon! Use individual download buttons above.")

else:
    st.info("👆 Upload images and click 'Process Batch' to get started")
