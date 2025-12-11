"""
AI Image Enhancement System - Home Page
Main entry point for the Streamlit application
"""

import streamlit as st
from utils.custom_css import apply_custom_css
from utils.helpers import initialize_session_state

# Page configuration
st.set_page_config(
    page_title="AI Image Enhancement System",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': None,
        'Report a bug': None,
        'About': "AI Image Enhancement System v2.0"
    }
)

# Apply custom CSS
apply_custom_css()

# Initialize session state
initialize_session_state()

# Hero Section
st.markdown("""
<div style="text-align: center; padding: 1.5rem 0 2rem 0;">
    <h1 style="font-size: 3rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent;
               background-clip: text; margin-bottom: 0.5rem; border: none; font-weight: 700;">
        🎨 AI Image Enhancement System
    </h1>
    <p style="font-size: 1.1rem; color: #64748B; margin: 0; max-width: 700px; margin: 0 auto;">
        Transform low-resolution images into high-quality outputs with AI-powered enhancement
    </p>
</div>
""", unsafe_allow_html=True)

# Key Features - Fixed Height Cards
st.markdown("<div style='margin: 2rem 0 1.5rem 0;'></div>", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3, gap="medium")

with col1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">⚡</div>
        <h3 class="feature-title">Lightning Fast</h3>
        <p class="feature-desc">Process images in under 1 second with optimized algorithms</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🎯</div>
        <h3 class="feature-title">3x Resolution</h3>
        <p class="feature-desc">Clean super-resolution upscaling with quality preservation</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🤖</div>
        <h3 class="feature-title">AI-Powered</h3>
        <p class="feature-desc">Advanced AI models for detection, enhancement & analysis</p>
    </div>
    """, unsafe_allow_html=True)

# Domain Selection Section
st.markdown("<div style='margin: 3rem 0 1rem 0;'><h2 style='text-align: center; color: #1E293B; font-size: 1.75rem;'>🎯 Choose Your Domain</h2><p style='text-align: center; color: #64748B; margin-top: 0.5rem;'>Select the domain that best matches your image type for optimized processing</p></div>", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3, gap="medium")

with col1:
    st.markdown("""
    <div class="domain-selection-card">
        <div class="domain-icon">🎨</div>
        <h3>Digital Art</h3>
        <p>Artwork, paintings, illustrations, digital designs</p>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Enhance Art Images →", use_container_width=True, type="primary", key="art"):
        st.switch_page("pages/1_🎨_Enhance_Image.py")

with col2:
    st.markdown("""
    <div class="domain-selection-card">
        <div class="domain-icon">🏥</div>
        <h3>Medical Imaging</h3>
        <p>X-rays, MRI, CT scans, histology, diagnostics</p>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Enhance Medical Images →", use_container_width=True, type="primary", key="medical"):
        st.switch_page("pages/1_🎨_Enhance_Image.py")

with col3:
    st.markdown("""
    <div class="domain-selection-card">
        <div class="domain-icon">🛰️</div>
        <h3>Satellite Imagery</h3>
        <p>Aerial photos, geographical data, satellite images</p>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Enhance Satellite Images →", use_container_width=True, type="primary", key="satellite"):
        st.switch_page("pages/1_🎨_Enhance_Image.py")

# System Stats - Equal Height Cards
st.markdown("<div style='margin: 3rem 0 1rem 0;'><h2 style='text-align: center; color: #1E293B; font-size: 1.75rem;'>📊 System Capabilities</h2></div>", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4, gap="medium")

with col1:
    st.markdown("""
    <div class="stats-card-equal">
        <div class="stats-value">50 MB</div>
        <div class="stats-label">Max File Size</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="stats-card-equal" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
        <div class="stats-value">3x</div>
        <div class="stats-label">Resolution Increase</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="stats-card-equal" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
        <div class="stats-value">&lt;1s</div>
        <div class="stats-label">Processing Time</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="stats-card-equal" style="background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);">
        <div class="stats-value">100</div>
        <div class="stats-label">Max Batch Size</div>
    </div>
    """, unsafe_allow_html=True)

# Features Overview - Equal Columns
st.markdown("<div style='margin: 3rem 0 1rem 0;'><h2 style='text-align: center; color: #1E293B; font-size: 1.75rem;'>✨ Key Features</h2></div>", unsafe_allow_html=True)

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("""
    <div class="info-card">
        <h3 style="color: #667eea; margin-top: 0;">🚀 Core Capabilities</h3>
        <ul style="margin: 0; padding-left: 1.5rem; color: #475569; line-height: 1.8;">
            <li><b>3x Super-Resolution</b>: Clean upscaling using OpenCV INTER_CUBIC</li>
            <li><b>Color Fidelity</b>: Maintains natural color relationships</li>
            <li><b>Edge Preservation</b>: No halos or artificial borders</li>
            <li><b>Noise Control</b>: Bilateral filtering for clean results</li>
            <li><b>Fast Processing</b>: Average 0.01-0.02 seconds per image</li>
        </ul>
        <h3 style="color: #667eea; margin-top: 1.5rem;">📊 Quality Metrics</h3>
        <ul style="margin: 0; padding-left: 1.5rem; color: #475569; line-height: 1.8;">
            <li><b>PSNR</b>: Peak Signal-to-Noise Ratio</li>
            <li><b>SSIM</b>: Structural Similarity Index</li>
            <li><b>LPIPS</b>: Learned Perceptual Image Patch Similarity</li>
            <li><b>Sharpness & Contrast</b>: Visual quality assessment</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3 style="color: #667eea; margin-top: 0;">🔍 Advanced Features</h3>
        <ul style="margin: 0; padding-left: 1.5rem; color: #475569; line-height: 1.8;">
            <li><b>Object Detection</b>: YOLOv8-powered object recognition</li>
            <li><b>AI Summarization</b>: Natural language descriptions (Llama3)</li>
            <li><b>Query System</b>: Ask questions about your images</li>
            <li><b>Batch Processing</b>: Handle up to 100 images simultaneously</li>
        </ul>
        <h3 style="color: #667eea; margin-top: 1.5rem;">📈 Analytics</h3>
        <ul style="margin: 0; padding-left: 1.5rem; color: #475569; line-height: 1.8;">
            <li><b>Performance Dashboard</b>: System-wide statistics</li>
            <li><b>Metrics Trends</b>: Track quality over time</li>
            <li><b>Image Comparison</b>: Side-by-side analysis</li>
            <li><b>PDF Reports</b>: Professional documentation</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Getting Started Tabs
st.markdown("<div style='margin: 3rem 0 1rem 0;'><h2 style='text-align: center; color: #1E293B; font-size: 1.75rem;'>🚀 Getting Started</h2></div>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📤 Single Image", "📦 Batch Processing", "📊 Analytics"])

with tab1:
    st.markdown("""
    <div class="tab-content">
        <h3>Enhance a Single Image</h3>
        <ol style="line-height: 2; color: #475569;">
            <li>Navigate to the <b>"Enhance Image"</b> page from the sidebar</li>
            <li>Select your image domain (Art, Medical, or Satellite)</li>
            <li>Upload your image (PNG, JPEG, TIFF, or DICOM)</li>
            <li>Click the <b>"Enhance Image"</b> button</li>
            <li>View results with side-by-side comparison</li>
            <li>Download the enhanced image or generate a PDF report</li>
        </ol>
        <div style="background: #EFF6FF; padding: 1rem; border-radius: 8px; margin-top: 1rem; border-left: 4px solid #3B82F6;">
            <p style="margin: 0;"><b>Supported Formats:</b> PNG, JPEG, JPG, TIFF, TIF, BMP, DICOM</p>
            <p style="margin: 0.5rem 0 0 0;"><b>Max File Size:</b> 50 MB  |  <b>Processing Time:</b> 0.01 - 5 seconds</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🎨 Start Enhancing →", key="start_enhance", type="primary"):
        st.switch_page("pages/1_🎨_Enhance_Image.py")

with tab2:
    st.markdown("""
    <div class="tab-content">
        <h3>Process Multiple Images</h3>
        <ol style="line-height: 2; color: #475569;">
            <li>Navigate to the <b>"Batch Processing"</b> page</li>
            <li>Select domain for all images</li>
            <li>Upload multiple images (up to 100)</li>
            <li>Click <b>"Process Batch"</b></li>
            <li>Monitor progress in real-time</li>
            <li>View all results in gallery view</li>
            <li>Download all enhanced images or generate batch report</li>
        </ol>
        <div style="background: #F0FDF4; padding: 1rem; border-radius: 8px; margin-top: 1rem; border-left: 4px solid #10B981;">
            <p style="margin: 0;"><b>Max Batch Size:</b> 100 images</p>
            <p style="margin: 0.5rem 0 0 0;"><b>Parallel Processing:</b> Yes  |  <b>Progress Tracking:</b> Real-time updates</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("📦 Start Batch Processing →", key="start_batch", type="primary"):
        st.switch_page("pages/2_📦_Batch_Processing.py")

with tab3:
    st.markdown("""
    <div class="tab-content">
        <h3>View Analytics & Metrics</h3>
        <ol style="line-height: 2; color: #475569;">
            <li>Navigate to the <b>"Dashboard"</b> page</li>
            <li>View system-wide statistics</li>
            <li>Analyze metrics trends over time</li>
            <li>Compare multiple images side-by-side</li>
            <li>Export data for further analysis</li>
            <li>Generate comprehensive reports</li>
        </ol>
        <div style="background: #FEF3C7; padding: 1rem; border-radius: 8px; margin-top: 1rem; border-left: 4px solid #F59E0B;">
            <p style="margin: 0;"><b>Metrics Available:</b> PSNR, SSIM, LPIPS, Processing Time, Success Rate</p>
            <p style="margin: 0.5rem 0 0 0;"><b>Time Ranges:</b> 7 days, 30 days, 90 days, All time  |  <b>Export Formats:</b> CSV, JSON, PDF</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("📊 View Dashboard →", key="start_dashboard", type="primary"):
        st.switch_page("pages/3_📊_Dashboard.py")

# Compact Footer
st.markdown("""
<div style="text-align: center; color: #94A3B8; padding: 2rem 0 1rem 0; font-size: 0.875rem; margin-top: 2rem; border-top: 1px solid #E2E8F0;">
    <p style="margin: 0;"><b style="color: #64748B;">AI Image Enhancement System v2.0</b></p>
    <p style="margin: 0.5rem 0 0 0;">Powered by ESRGAN · YOLOv8 · Llama3 | Built with Streamlit & Python</p>
</div>
""", unsafe_allow_html=True)
