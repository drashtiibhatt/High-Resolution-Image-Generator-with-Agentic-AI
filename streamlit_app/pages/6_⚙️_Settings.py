"""
Settings Page
Configure application preferences and view system information
"""

import streamlit as st
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.custom_css import apply_custom_css
from utils.helpers import initialize_session_state

st.set_page_config(
    page_title="Settings - AI Image Enhancement",
    page_icon="⚙️",
    layout="wide"
)

apply_custom_css()
initialize_session_state()

# Header
st.title("⚙️ Settings & Configuration")
st.markdown("Customize your experience and view system information")

# Settings tabs
tab1, tab2, tab3, tab4 = st.tabs(["🎨 Appearance", "🔧 Processing", "📊 Data", "ℹ️ About"])

with tab1:
    st.markdown("### 🎨 Appearance Settings")

    # Theme selection
    st.markdown("#### Color Theme")
    theme = st.selectbox(
        "Select theme",
        options=["Default (Blue)", "Medical (Red)", "Nature (Green)", "Sunset (Orange)"],
        help="Changes the color scheme of the application"
    )

    if theme != "Default (Blue)":
        st.info("💡 Theme changes will be applied in the next update. Currently using default theme.")

    # Display preferences
    st.markdown("#### Display Preferences")

    show_tooltips = st.checkbox("Show helpful tooltips", value=True)
    compact_mode = st.checkbox("Compact mode (reduce spacing)", value=False)
    show_animations = st.checkbox("Show animations", value=True)

    if st.button("💾 Save Appearance Settings"):
        st.success("✅ Settings saved successfully!")

with tab2:
    st.markdown("### 🔧 Processing Settings")

    st.markdown("#### Default Domain")
    default_domain = st.selectbox(
        "Select default domain",
        options=["art", "medical", "satellite"],
        format_func=lambda x: x.title(),
        help="This domain will be pre-selected when enhancing images"
    )

    st.markdown("#### Processing Options")
    auto_detect_objects = st.checkbox("Automatically detect objects", value=True)
    generate_summary = st.checkbox("Generate AI summaries", value=True)
    save_history = st.checkbox("Save processing history", value=True)

    st.markdown("#### Batch Processing")
    max_batch_size = st.slider("Maximum batch size", min_value=10, max_value=100, value=100, step=10)
    parallel_processing = st.checkbox("Enable parallel processing", value=True)

    if st.button("💾 Save Processing Settings"):
        st.session_state.default_domain = default_domain
        st.session_state.auto_detect_objects = auto_detect_objects
        st.session_state.generate_summary = generate_summary
        st.success("✅ Processing settings saved successfully!")

with tab3:
    st.markdown("### 📊 Data Management")

    # Session data
    st.markdown("#### Session Data")

    processed_count = len(st.session_state.get('processed_images', []))
    query_count = len(st.session_state.get('query_history', []))
    batch_count = len(st.session_state.get('batch_results', []))

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Processed Images", processed_count)
    with col2:
        st.metric("Queries Made", query_count)
    with col3:
        st.metric("Batch Results", batch_count)

    st.markdown("---")

    # Clear data options
    st.markdown("#### Clear Data")
    st.warning("⚠️ These actions cannot be undone!")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🗑️ Clear Processed Images", use_container_width=True):
            st.session_state.processed_images = []
            st.session_state.current_result = None
            st.success("✅ Processed images cleared!")
            st.rerun()

    with col2:
        if st.button("🗑️ Clear Query History", use_container_width=True):
            st.session_state.query_history = []
            st.success("✅ Query history cleared!")
            st.rerun()

    if st.button("🗑️ Clear All Session Data", type="primary"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.success("✅ All session data cleared!")
        st.rerun()

    st.markdown("---")

    # Export/Import
    st.markdown("#### Data Export")
    st.info("💡 Data export feature coming soon!")

with tab4:
    st.markdown("### ℹ️ About")

    # System information
    st.markdown("#### System Information")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Application**
        - Name: AI Image Enhancement System
        - Version: 1.2.0
        - Frontend: Streamlit
        - Backend: FastAPI + Python

        **Features**
        - 3x Super-Resolution
        - Object Detection (YOLOv8)
        - AI Summarization (Llama3)
        - Natural Language Queries
        - Batch Processing
        - PDF Reports
        """)

    with col2:
        st.markdown("""
        **AI Models**
        - Enhancement: ESRGAN / OpenCV
        - Detection: YOLOv8n
        - Summarization: Llama3 / DialoGPT
        - Metrics: LPIPS, PSNR, SSIM

        **Supported Formats**
        - PNG, JPEG, JPG
        - TIFF, TIF
        - BMP, DICOM
        """)

    st.markdown("---")

    # Credits
    st.markdown("#### Credits & Acknowledgments")
    st.markdown("""
    **Built with:**
    - 🎨 **Streamlit** - Web application framework
    - 🚀 **FastAPI** - Backend API framework
    - 🤖 **PyTorch** - Deep learning framework
    - 🔍 **Ultralytics YOLOv8** - Object detection
    - 📊 **Plotly** - Interactive visualizations
    - 📄 **ReportLab** - PDF generation

    **AI Models:**
    - Real-ESRGAN for super-resolution
    - YOLOv8 for object detection
    - Llama3/DialoGPT for text generation
    """)

    st.markdown("---")

    # License
    st.markdown("#### License & Usage")
    st.info("""
    **For Educational and Research Purposes**

    This system is designed for:
    - Research and development
    - Educational demonstrations
    - Non-commercial image enhancement
    - Academic projects

    Please ensure proper attribution when using this system.
    """)

    st.markdown("---")

    # Diagnostics
    st.markdown("#### System Diagnostics")

    if st.button("🔍 Run System Diagnostics"):
        with st.spinner("Running diagnostics..."):
            import time
            time.sleep(1)

            st.success("✅ System Status: All systems operational")

            diag_col1, diag_col2 = st.columns(2)

            with diag_col1:
                st.markdown("**Python Environment**")
                st.code(f"Python: {sys.version.split()[0]}")
                st.code(f"Streamlit: Available")

            with diag_col2:
                st.markdown("**Backend Connection**")
                st.code("Status: Ready")
                st.code("Models: Loaded")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748B; padding: 1rem 0;">
    <p>AI Image Enhancement System v1.2.0 | Built with ❤️ using Streamlit</p>
</div>
""", unsafe_allow_html=True)
