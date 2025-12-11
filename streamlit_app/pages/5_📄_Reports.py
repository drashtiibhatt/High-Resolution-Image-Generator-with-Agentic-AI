"""
Reports Page
Generate and download PDF reports for processed images
"""

import streamlit as st
import sys
import os
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.custom_css import apply_custom_css
from utils.helpers import initialize_session_state

st.set_page_config(
    page_title="Reports - AI Image Enhancement",
    page_icon="📄",
    layout="wide"
)

apply_custom_css()
initialize_session_state()

# Header
st.title("📄 Report Generation")
st.markdown("Generate comprehensive PDF reports for your processed images")

# Report type selection
st.markdown("### 📋 Select Report Type")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="domain-card">
        <div style="font-size: 3rem; margin-bottom: 1rem;">📊</div>
        <h3>Single Image Report</h3>
        <p style="color: #64748B;">Detailed analysis of one processed image</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="domain-card">
        <div style="font-size: 3rem; margin-bottom: 1rem;">📦</div>
        <h3>Batch Report</h3>
        <p style="color: #64748B;">Summary of multiple processed images</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="domain-card">
        <div style="font-size: 3rem; margin-bottom: 1rem;">📈</div>
        <h3>Analytics Report</h3>
        <p style="color: #64748B;">System-wide performance metrics</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Single image report
st.markdown("### 📊 Single Image Report")

if 'processed_images' in st.session_state and st.session_state.processed_images:
    images = st.session_state.processed_images

    # Select image
    image_options = [f"Image {i+1}: {img.get('filename', 'Unknown')}" for i, img in enumerate(images)]
    selected_image_idx = st.selectbox("Select an image:", range(len(images)), format_func=lambda x: image_options[x])

    if selected_image_idx is not None:
        selected_image = images[selected_image_idx]

        # Show preview
        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("#### Report Preview")

            # Show image
            if 'enhanced_image' in selected_image:
                enhanced = selected_image['enhanced_image']
                if isinstance(enhanced, bytes):
                    from utils.helpers import convert_bytes_to_pil
                    enhanced = convert_bytes_to_pil(enhanced)
                st.image(enhanced, use_container_width=True)

        with col2:
            st.markdown("#### Report Contents")
            st.markdown("""
            **The PDF report will include:**

            ✅ Original and enhanced images side-by-side
            ✅ Quality metrics (PSNR, SSIM, LPIPS)
            ✅ Processing time and performance
            ✅ Detected objects with confidence scores
            ✅ AI-generated summary
            ✅ Technical details
            ✅ Conclusions and recommendations

            **Report Format:** Professional PDF
            **Pages:** 3-5 pages
            **Generation Time:** ~2 seconds
            """)

        # Generate button
        if st.button("📥 Generate PDF Report", type="primary", use_container_width=True):
            try:
                from src.reports.pdf_generator import PDFReportGenerator

                with st.spinner("Generating PDF report..."):
                    # Create PDF generator
                    pdf_gen = PDFReportGenerator()

                    # Check if image_id exists
                    if 'image_id' in selected_image:
                        # Generate comprehensive report (returns the path)
                        report_path = pdf_gen.generate_comprehensive_report(selected_image['image_id'])

                        # Read PDF file
                        with open(report_path, 'rb') as f:
                            pdf_bytes = f.read()

                        # Download button
                        st.download_button(
                            label="📥 Download PDF Report",
                            data=pdf_bytes,
                            file_name=f"enhancement_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )

                        st.success(f"✅ Report generated successfully! Saved to: {report_path}")
                    else:
                        st.warning("⚠️ This image doesn't have a database ID. PDF generation requires database storage.")
                        st.info("💡 To generate PDF reports, process images through the backend API which stores them in the database.")

            except Exception as e:
                st.error(f"❌ Error generating report: {str(e)}")
                st.info("💡 Tip: Make sure the image was processed through the complete pipeline with database storage.")

else:
    st.info("👈 No processed images available. Process some images first to generate reports.")

# Batch report
st.markdown("---")
st.markdown("### 📦 Batch Report")

if 'batch_results' in st.session_state and st.session_state.batch_results:
    batch_results = st.session_state.batch_results

    st.success(f"✅ {len(batch_results)} images available for batch report")

    # Report settings
    include_all_metrics = st.checkbox("Include all metrics", value=True)
    include_images = st.checkbox("Include images in report", value=True)

    if st.button("📥 Generate Batch Report", type="primary", use_container_width=True):
        with st.spinner("Generating batch report..."):
            st.info("🔄 Batch report generation coming soon!")
            st.markdown("""
            **The batch report will include:**
            - Summary of all processed images
            - Average quality metrics
            - Processing time statistics
            - Success/failure breakdown
            - Individual image details (optional)
            """)
else:
    st.info("No batch results available. Use Batch Processing to process multiple images.")

# Analytics report
st.markdown("---")
st.markdown("### 📈 Analytics Report")

st.markdown("Generate a comprehensive analytics report of all system activity")

# Date range
col1, col2 = st.columns(2)
with col1:
    start_date = st.date_input("Start Date")
with col2:
    end_date = st.date_input("End Date")

# Report options
include_trends = st.checkbox("Include trends and charts", value=True)
include_domain_analysis = st.checkbox("Include domain analysis", value=True)

if st.button("📥 Generate Analytics Report", type="primary", use_container_width=True):
    with st.spinner("Generating analytics report..."):
        st.info("🔄 Analytics report generation coming soon!")
        st.markdown("""
        **The analytics report will include:**
        - System-wide statistics
        - Processing time trends
        - Quality metrics distribution
        - Domain performance comparison
        - Success rate analysis
        - Resource utilization
        """)

# Report history
st.markdown("---")
st.markdown("### 📜 Report History")

st.info("Report history tracking coming soon. Generated reports will appear here.")

# Help section
st.markdown("---")
st.markdown("### ❓ Report Generation Help")

with st.expander("How do PDF reports work?"):
    st.markdown("""
    PDF reports are generated using the ReportLab library and include:
    - Professional formatting
    - Side-by-side image comparison
    - Comprehensive metrics tables
    - Charts and visualizations
    - Technical details and conclusions

    **Note:** For full PDF report functionality, images must be processed through
    the backend API which stores them in the database with assigned IDs.
    """)

with st.expander("Can I customize report contents?"):
    st.markdown("""
    Currently, reports include all available metrics and information.
    Custom report templates will be available in future updates.
    """)

with st.expander("Where are reports saved?"):
    st.markdown("""
    Reports are generated in the `reports/` directory of the project.
    You can download them directly from this interface.
    """)
