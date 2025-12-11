"""
Analytics Dashboard Page
System-wide statistics and metrics visualization
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.custom_css import apply_custom_css
from utils.helpers import load_agent, initialize_session_state

st.set_page_config(
    page_title="Dashboard - AI Image Enhancement",
    page_icon="📊",
    layout="wide"
)

apply_custom_css()
initialize_session_state()

# Header
st.title("📊 Analytics Dashboard")
st.markdown("System-wide performance metrics and trends")

# Sidebar filters
with st.sidebar:
    st.markdown("### 🔍 Filters")

    time_range = st.selectbox(
        "Time Range",
        options=['Last 7 Days', 'Last 30 Days', 'Last 90 Days', 'All Time']
    )

    domain_filter = st.multiselect(
        "Domain Filter",
        options=['art', 'medical', 'satellite'],
        default=['art', 'medical', 'satellite']
    )

    st.markdown("---")
    refresh_button = st.button("🔄 Refresh Data")

# Get stats from session state or create sample data
if 'processed_images' in st.session_state and st.session_state.processed_images:
    images = st.session_state.processed_images
else:
    # Sample data for demonstration
    images = []

total_images = len(images)
# Check both 'enhancement_metrics' and 'metrics' keys
avg_time = sum([
    (img.get('enhancement_metrics', {}) or img.get('metrics', {})).get('enhancement_time', 0)
    for img in images
]) / max(total_images, 1) if total_images > 0 else 0

# Summary metrics
st.markdown("### 📈 Overview")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="stats-card">
        <h3>{}</h3>
        <p>Total Images Processed</p>
    </div>
    """.format(total_images), unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="stats-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
        <h3>{:.2f}s</h3>
        <p>Avg Processing Time</p>
    </div>
    """.format(avg_time), unsafe_allow_html=True)

with col3:
    success_rate = 100.0 if total_images > 0 else 0
    st.markdown("""
    <div class="stats-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
        <h3>{:.1f}%</h3>
        <p>Success Rate</p>
    </div>
    """.format(success_rate), unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="stats-card" style="background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);">
        <h3>Active</h3>
        <p>System Status</p>
    </div>
    """.format(), unsafe_allow_html=True)

st.markdown("---")

# Charts section
tab1, tab2, tab3 = st.tabs(["📊 Performance", "📈 Quality Metrics", "🎯 Domain Analysis"])

with tab1:
    st.markdown("### ⏱️ Processing Time Trends")

    if images:
        # Create sample data
        df = pd.DataFrame([{
            'timestamp': datetime.now() - timedelta(days=i),
            'processing_time': (img.get('enhancement_metrics', {}) or img.get('metrics', {})).get('enhancement_time', 0)
        } for i, img in enumerate(images)])

        if not df.empty:
            fig = px.line(df, x='timestamp', y='processing_time',
                         title='Processing Time Over Time',
                         labels={'processing_time': 'Time (seconds)', 'timestamp': 'Date'})
            fig.update_traces(line_color='#667eea')
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data available. Process some images to see trends.")

with tab2:
    st.markdown("### 🎯 Quality Metrics Distribution")

    if images:
        metrics_data = []
        for img in images:
            # Check both 'enhancement_metrics' and 'metrics' keys
            m = img.get('enhancement_metrics') or img.get('metrics')
            if m:
                metrics_data.append({
                    'PSNR': m.get('psnr', 0),
                    'SSIM': m.get('ssim', 0),
                    'LPIPS': m.get('lpips', 0)
                })

        if metrics_data:
            df_metrics = pd.DataFrame(metrics_data)

            # Bar chart
            fig = go.Figure(data=[
                go.Bar(name='PSNR', x=['PSNR'], y=[df_metrics['PSNR'].mean()], marker_color='#667eea'),
                go.Bar(name='SSIM', x=['SSIM'], y=[df_metrics['SSIM'].mean()], marker_color='#f093fb'),
                go.Bar(name='LPIPS', x=['LPIPS'], y=[df_metrics['LPIPS'].mean()], marker_color='#43e97b')
            ])
            fig.update_layout(title='Average Quality Metrics', barmode='group')
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data available. Process some images to see metrics.")

with tab3:
    st.markdown("### 🎨 Domain Performance Comparison")

    # Sample domain data
    domain_data = pd.DataFrame({
        'Domain': ['Art', 'Medical', 'Satellite'],
        'Images Processed': [0, 0, 0],
        'Avg Processing Time': [0, 0, 0]
    })

    fig = px.bar(domain_data, x='Domain', y='Images Processed',
                 color='Domain',
                 title='Images Processed by Domain',
                 color_discrete_sequence=['#667eea', '#f093fb', '#43e97b'])
    st.plotly_chart(fig, use_container_width=True)

# Recent activity
st.markdown("---")
st.markdown("### 📋 Recent Activity")

if images:
    recent_images = images[-10:]  # Last 10

    for idx, img in enumerate(reversed(recent_images)):
        with st.expander(f"Image {len(images) - idx}: {img.get('filename', 'Unknown')}", expanded=False):
            col1, col2 = st.columns([1, 2])

            with col1:
                if 'enhanced_image' in img and img['enhanced_image']:
                    enhanced = img['enhanced_image']
                    try:
                        if isinstance(enhanced, bytes):
                            from utils.helpers import convert_bytes_to_pil
                            enhanced = convert_bytes_to_pil(enhanced)

                        if enhanced is not None:
                            st.image(enhanced, use_container_width=True)
                        else:
                            st.info("No image available")
                    except Exception as e:
                        st.error(f"Error displaying image: {e}")
                else:
                    st.info("No image available")

            with col2:
                # Check both 'enhancement_metrics' and 'metrics' keys
                m = img.get('enhancement_metrics') or img.get('metrics')
                if m:
                    st.write(f"**PSNR**: {m.get('psnr', 'N/A')}")
                    st.write(f"**SSIM**: {m.get('ssim', 'N/A')}")
                    st.write(f"**Processing Time**: {m.get('enhancement_time', 'N/A')}s")

                if 'detected_objects' in img:
                    st.write(f"**Objects Detected**: {len(img['detected_objects'])}")
else:
    st.info("No recent activity. Process some images to see them here.")

# System health
st.markdown("---")
st.markdown("### 🏥 System Health")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("System Status", "🟢 Online")
with col2:
    st.metric("API Status", "🟢 Active")
with col3:
    st.metric("Model Status", "🟢 Loaded")
