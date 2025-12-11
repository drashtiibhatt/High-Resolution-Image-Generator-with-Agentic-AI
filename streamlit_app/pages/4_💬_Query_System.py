"""
Query System Page
Natural language Q&A about processed images and results
"""

import streamlit as st
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.custom_css import apply_custom_css
from utils.helpers import load_agent, get_example_queries, initialize_session_state
from utils.validators import validate_query

st.set_page_config(
    page_title="Query System - AI Image Enhancement",
    page_icon="💬",
    layout="wide"
)

apply_custom_css()
initialize_session_state()

# Header
st.title("💬 Intelligent Query System")
st.markdown("Ask questions about your processed images using natural language")

# Load agent
agent = load_agent()

# Example queries sidebar
with st.sidebar:
    st.markdown("### 💡 Example Queries")

    example_queries = get_example_queries()

    st.markdown("**Click to use:**")
    for query in example_queries[:6]:
        if st.button(query, key=f"example_{query[:20]}", use_container_width=True):
            st.session_state.selected_query = query

    st.markdown("---")
    st.markdown("### 📊 Query Stats")
    st.metric("Total Queries", len(st.session_state.get('query_history', [])))

# Main query interface
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 🔍 Ask a Question")

    # Query input
    query_text = st.text_area(
        "Enter your question:",
        value=st.session_state.get('selected_query', ''),
        height=100,
        placeholder="Example: What is the average PSNR value of my processed images?"
    )

    # Submit button
    if st.button("🚀 Submit Query", type="primary", use_container_width=True):
        if query_text:
            # Validate query
            is_valid, error_msg = validate_query(query_text)

            if not is_valid:
                st.error(f"❌ {error_msg}")
            else:
                try:
                    with st.spinner("Processing query..."):
                        # Get image_id from current result if available
                        image_id = None
                        if 'current_result' in st.session_state and st.session_state.current_result:
                            image_id = st.session_state.current_result.get('image_id')

                        # If no current result, try to get the most recent image
                        elif 'processed_images' in st.session_state and st.session_state.processed_images:
                            last_image = st.session_state.processed_images[-1]
                            image_id = last_image.get('image_id')

                        # Generate answer (backend handles context internally)
                        answer = agent.query_results(query_text, image_id=image_id)

                        # Add to history
                        if 'query_history' not in st.session_state:
                            st.session_state.query_history = []

                        st.session_state.query_history.append({
                            'query': query_text,
                            'answer': answer,
                            'timestamp': st.session_state.get('timestamp', 'N/A')
                        })

                        # Show answer
                        st.markdown("### 💡 Answer")
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #667eea22 0%, #764ba222 100%);
                                    padding: 1.5rem; border-radius: 10px; border-left: 4px solid #667eea;">
                            {answer}
                        </div>
                        """, unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"❌ Error processing query: {str(e)}")
        else:
            st.warning("⚠️ Please enter a question")

    # Clear button
    if st.button("🗑️ Clear", use_container_width=True):
        if 'selected_query' in st.session_state:
            del st.session_state.selected_query
        st.rerun()

with col2:
    st.markdown("### 📋 Query Tips")
    st.markdown("""
    **You can ask about:**
    - Quality metrics (PSNR, SSIM, LPIPS)
    - Processing times
    - Detected objects
    - Image comparisons
    - System statistics
    - Enhancement results

    **Example questions:**
    - "What is the PSNR value?"
    - "How many objects were detected?"
    - "What was the processing time?"
    - "Show me quality metrics"
    """)

# Query history
st.markdown("---")
st.markdown("### 📜 Query History")

if 'query_history' in st.session_state and st.session_state.query_history:
    history = st.session_state.query_history

    # Show recent queries
    for idx, item in enumerate(reversed(history[-10:])):  # Last 10
        with st.expander(f"Q: {item['query'][:60]}...", expanded=(idx == 0)):
            st.markdown(f"**Question:** {item['query']}")
            st.markdown(f"**Answer:** {item['answer']}")
            st.caption(f"Asked at: {item.get('timestamp', 'Unknown')}")

    # Clear history button
    if st.button("🗑️ Clear History"):
        st.session_state.query_history = []
        st.rerun()
else:
    st.info("No query history yet. Ask a question above to get started!")

# FAQ section
st.markdown("---")
st.markdown("### ❓ Frequently Asked Questions")

with st.expander("How does the query system work?"):
    st.markdown("""
    The query system uses natural language processing to understand your questions
    and provide relevant answers based on your processed images and system data.
    It can answer questions about quality metrics, processing times, detected objects, and more.
    """)

with st.expander("What kind of questions can I ask?"):
    st.markdown("""
    You can ask about:
    - Image quality metrics (PSNR, SSIM, LPIPS)
    - Processing performance (time, success rate)
    - Detected objects and their properties
    - Comparisons between images
    - System statistics and health
    - Enhancement results and improvements
    """)

with st.expander("Why do I get generic answers?"):
    st.markdown("""
    If you haven't processed any images yet, the system has limited context to work with.
    Process some images first to get more detailed and specific answers to your questions.
    """)
