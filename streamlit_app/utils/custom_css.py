"""
Custom CSS styling for the Streamlit app
"""

CUSTOM_CSS = """
<style>
    /* Main container styling */
    .main {
        padding: 0rem 1rem;
    }

    /* Header styling */
    h1 {
        color: #1E293B;
        font-weight: 700;
        padding-bottom: 1rem;
        border-bottom: 3px solid #2563EB;
    }

    h2 {
        color: #334155;
        font-weight: 600;
        margin-top: 2rem;
    }

    h3 {
        color: #475569;
        font-weight: 600;
    }

    /* Card styling */
    .stCard {
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        padding: 1.5rem;
        background: white;
        margin-bottom: 1rem;
    }

    /* Metric card styling */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #2563EB;
    }

    [data-testid="stMetricLabel"] {
        font-size: 1rem;
        font-weight: 500;
        color: #64748B;
    }

    [data-testid="stMetricDelta"] {
        font-size: 0.875rem;
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }

    .stButton > button:active {
        transform: translateY(0);
    }

    /* File uploader styling */
    [data-testid="stFileUploader"] {
        border: 2px dashed #CBD5E1;
        border-radius: 10px;
        padding: 2rem;
        background: #F8FAFC;
        transition: all 0.3s ease;
    }

    [data-testid="stFileUploader"]:hover {
        border-color: #2563EB;
        background: #EFF6FF;
    }

    /* Select box styling */
    .stSelectbox {
        border-radius: 8px;
    }

    /* Text input styling */
    .stTextInput > div > div > input {
        border-radius: 8px;
        border: 2px solid #E2E8F0;
        padding: 0.75rem;
        font-size: 1rem;
    }

    .stTextInput > div > div > input:focus {
        border-color: #2563EB;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.1);
    }

    /* Sidebar styling - Professional Look */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1E293B 0%, #334155 100%);
        padding-top: 1rem;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 2rem;
    }

    /* Make ALL sidebar text white/light colored */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] *,
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] div {
        color: white !important;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] h5,
    [data-testid="stSidebar"] h6 {
        color: white !important;
        font-weight: 600;
    }

    /* Sidebar navigation links styling */
    [data-testid="stSidebar"] .css-1544g2n,
    [data-testid="stSidebar"] a {
        color: rgba(255, 255, 255, 0.9) !important;
        text-decoration: none;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        transition: all 0.2s ease;
    }

    [data-testid="stSidebar"] a:hover {
        background: rgba(255, 255, 255, 0.1);
        color: white !important;
    }

    /* Radio button styling */
    [data-testid="stSidebar"] .stRadio > label {
        color: white !important;
        font-weight: 500;
        font-size: 0.95rem;
    }

    /* Selectbox in sidebar */
    [data-testid="stSidebar"] .stSelectbox label {
        color: white !important;
        font-weight: 500;
        font-size: 0.95rem;
    }

    /* Button text in sidebar */
    [data-testid="stSidebar"] button {
        color: white !important;
        border-radius: 8px;
        transition: all 0.2s ease;
    }

    [data-testid="stSidebar"] button:hover {
        background: rgba(255, 255, 255, 0.15) !important;
        transform: translateX(2px);
    }

    /* Sidebar header/logo area */
    [data-testid="stSidebar"] .element-container:first-child {
        padding-bottom: 1rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 1rem;
    }

    /* Progress bar styling */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }

    /* Success message styling */
    .stSuccess {
        background-color: #D1FAE5;
        border-left: 4px solid #10B981;
        border-radius: 8px;
        padding: 1rem;
        color: #065F46;
    }

    /* Error message styling */
    .stError {
        background-color: #FEE2E2;
        border-left: 4px solid #EF4444;
        border-radius: 8px;
        padding: 1rem;
        color: #991B1B;
    }

    /* Warning message styling */
    .stWarning {
        background-color: #FEF3C7;
        border-left: 4px solid #F59E0B;
        border-radius: 8px;
        padding: 1rem;
        color: #92400E;
    }

    /* Info message styling */
    .stInfo {
        background-color: #DBEAFE;
        border-left: 4px solid #3B82F6;
        border-radius: 8px;
        padding: 1rem;
        color: #1E40AF;
    }

    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #F8FAFC;
        border-radius: 8px;
        border: 1px solid #E2E8F0;
        font-weight: 600;
        color: #1E293B;
    }

    .streamlit-expanderHeader:hover {
        background-color: #EFF6FF;
        border-color: #2563EB;
    }

    /* Table styling */
    .stDataFrame {
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    }

    /* Code block styling */
    .stCodeBlock {
        border-radius: 8px;
        background-color: #1E293B;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        justify-content: center;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        font-weight: 500;
    }

    .stTabs [data-baseweb="tab"]:hover {
        background-color: #EFF6FF;
    }

    .stTabs [aria-selected="true"] {
        background-color: #2563EB;
        color: white;
        border-color: #2563EB;
    }

    /* Spinner styling */
    .stSpinner > div {
        border-top-color: #2563EB;
    }

    /* Download button styling */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #10B981 0%, #059669 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stDownloadButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }

    ::-webkit-scrollbar-track {
        background: #F1F5F9;
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb {
        background: #CBD5E1;
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: #94A3B8;
    }

    /* Image container styling */
    .image-container {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 1rem 0;
    }

    /* Stats card */
    .stats-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }

    .stats-card h3 {
        color: white;
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }

    .stats-card p {
        color: rgba(255, 255, 255, 0.9);
        margin: 0.5rem 0 0 0;
        font-size: 0.875rem;
    }

    /* Feature card - Responsive & Properly Sized */
    .feature-card {
        background: white;
        border: 2px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        min-height: 220px;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
        align-items: center;
        transition: all 0.3s ease;
    }

    .feature-card:hover {
        border-color: #667eea;
        box-shadow: 0 8px 16px rgba(102, 126, 234, 0.15);
        transform: translateY(-4px);
    }

    .feature-icon {
        font-size: 2.5rem;
        margin-bottom: 1rem;
        line-height: 1;
    }

    .feature-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1E293B;
        margin: 0 0 0.75rem 0;
        line-height: 1.3;
    }

    .feature-desc {
        font-size: 0.875rem;
        color: #64748B;
        margin: 0;
        line-height: 1.5;
        padding: 0 0.5rem;
    }

    /* Domain Selection Card - Responsive & Properly Sized */
    .domain-selection-card {
        background: linear-gradient(135deg, #F8FAFC 0%, #FFFFFF 100%);
        border: 2px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        min-height: 200px;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
        align-items: center;
        transition: all 0.3s ease;
        margin-bottom: 1rem;
    }

    .domain-selection-card:hover {
        border-color: #667eea;
        box-shadow: 0 6px 12px rgba(102, 126, 234, 0.12);
        transform: translateY(-2px);
    }

    .domain-icon {
        font-size: 2.25rem;
        margin-bottom: 1rem;
        line-height: 1;
    }

    .domain-selection-card h3 {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1E293B;
        margin: 0 0 0.75rem 0;
        line-height: 1.3;
    }

    .domain-selection-card p {
        font-size: 0.85rem;
        color: #64748B;
        margin: 0;
        line-height: 1.5;
        padding: 0 0.25rem;
    }

    /* Stats Card - Responsive & Properly Sized */
    .stats-card-equal {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.25rem;
        border-radius: 12px;
        text-align: center;
        min-height: 140px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
    }

    .stats-card-equal:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.15);
    }

    .stats-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: white;
        margin: 0 0 0.5rem 0;
        line-height: 1;
    }

    .stats-label {
        font-size: 0.85rem;
        color: rgba(255, 255, 255, 0.95);
        margin: 0;
        font-weight: 500;
        line-height: 1.3;
        padding: 0 0.5rem;
    }

    /* Info Card - Equal Height */
    .info-card {
        background: white;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.75rem;
        height: 100%;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    }

    .info-card h3 {
        margin-bottom: 1rem;
    }

    /* Tab Content */
    .tab-content {
        padding: 0.5rem 0;
    }

    .tab-content h3 {
        color: #1E293B;
        margin-bottom: 1rem;
        font-size: 1.25rem;
    }

    /* Domain card (legacy - keeping for backward compatibility) */
    .domain-card {
        background: white;
        border: 2px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
        cursor: pointer;
    }

    .domain-card:hover {
        border-color: #2563EB;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.15);
        transform: translateY(-4px);
    }

    .domain-card.selected {
        border-color: #2563EB;
        background: #EFF6FF;
    }

    /* Fade in animation */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .fade-in {
        animation: fadeIn 0.5s ease-out;
    }
</style>
"""


def apply_custom_css():
    """Apply custom CSS to Streamlit app"""
    import streamlit as st
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
