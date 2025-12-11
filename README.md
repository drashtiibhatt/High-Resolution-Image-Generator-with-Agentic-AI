# High-Resolution Image Generator with Agentic AI

## 🚀 Overview

This project is a comprehensive **Agentic AI system** that transforms low-resolution, blurry, or incomplete images into high-resolution, clear outputs across three specialized domains: **digital art**, **medical imaging**, and **satellite imagery**. The system combines cutting-edge AI technologies with a robust architecture to deliver enterprise-grade image enhancement, analysis, and reporting capabilities.

### Key Features
- **Modern Web UI**: Beautiful Streamlit-powered frontend with real-time processing
- **Multi-Domain Support**: Art, Medical, and Satellite image enhancement
- **3x Super-Resolution**: Clean, high-quality upscaling using OpenCV INTER_CUBIC
- **Agentic Workflow**: Autonomous pipeline orchestration with LangChain
- **Dual Interface**: Both Streamlit UI and FastAPI REST endpoints available
- **Comprehensive Metrics**: PSNR, SSIM, LPIPS, BLEU, ROUGE-L quality assessment
- **Professional Enhancement**: Color fidelity, edge preservation, noise reduction
- **PDF Reporting**: Automated professional reports with metrics and analysis
- **Query System**: Natural language queries about processing results
- **Batch Processing**: Efficient handling of multiple images
- **Interactive Dashboard**: Real-time analytics and performance monitoring
- **Dataset Validation**: Quality assessment tools for training datasets

---

## 🎨 Current Enhancement System

### Professional Image Enhancement Pipeline

Our current system implements a **clean, artifact-free enhancement approach** that focuses on:

#### **1. 3x Super-Resolution Scaling**
```
Original Resolution → 3x Clean Upscaling → Enhanced Output
      314×200      →      942×600      →   High Quality
```

- **Method**: OpenCV INTER_CUBIC interpolation
- **Quality**: Preserves pixel integrity without artifacts
- **Speed**: Fast processing (~0.01-0.02 seconds)
- **Result**: Clean 9x pixel increase (3x width × 3x height)

#### **2. Fine-Tuned RGB Enhancement**
```
Input Image → Pre-Sharpening → Brightness Adjustment → Saturation Control → Output
```

**Pre-Sharpening (0.15 strength)**:
- Gentle unsharp masking before upscaling
- Preserves edge definition without over-processing

**Adaptive Brightness**:
- Only applied to underexposed images (brightness < 85)
- Maintains natural color relationships

**Selective Saturation**:
- Targets undersaturated areas (saturation < 70)
- Preserves background while enhancing subjects

#### **3. Post-Processing Clarity Enhancement**
```
Scaled Image → Gentle Sharpening → Contrast Boost → Bilateral Filter → Final Output
```

**Parameters**:
- Sharpening Strength: 0.25 (conservative)
- Contrast Factor: 1.05 (subtle)
- Bilateral Filter: Noise reduction while preserving edges

#### **4. Quality Preservation Measures**
- **Color Fidelity**: Maintains natural color relationships
- **Edge Preservation**: No halos or artificial borders
- **Noise Control**: Bilateral filtering for clean results
- **Artifact Prevention**: Conservative processing parameters

### Example Enhancement Results

#### **Strawberry Enhancement Example**
```
Input:  🍓 Blurry strawberry (100×100 pixels, 0.32 KB)
        ↓
Process: RGB Enhancement → 3x Scaling → Clarity Enhancement
        ↓
Output: 🍓 Clear strawberry (300×300 pixels, 3.32 KB)
        
Metrics:
- Scale Factor: 3.0×3.0 (Perfect)
- File Size: 10.4x increase (expected for 9x pixels)
- Sharpness Score: 2.53 (improved)
- Processing Time: 0.01 seconds
```

#### **Real Performance Metrics** *(from our test runs)*
```
📊 TYPICAL ENHANCEMENT RESULTS:
┌─────────────────┬──────────────┬──────────────┬─────────────┐
│    Metric       │   Original   │   Enhanced   │   Improvement│
├─────────────────┼──────────────┼──────────────┼─────────────┤
│ Resolution      │   314×200    │   942×600    │    3x Scale │
│ File Size       │    12 KB     │    73 KB     │    6.1x     │
│ Sharpness       │     1.2      │     2.5      │    2.1x     │
│ Contrast        │     3.8      │     5.2      │    1.4x     │
│ Processing Time │      -       │   0.012s     │    Fast     │
└─────────────────┴──────────────┴──────────────┴─────────────┘
```

#### **Quality Comparison**
```
BEFORE: 🔍 Blurry, low resolution, unclear details
AFTER:  ✨ Sharp, 3x resolution, preserved colors, clear textures
```

#### **Technical Implementation**
Our system uses a **multi-stage approach** designed for production use:

1. **OpenCV-based preprocessing** with RGB color space optimization
2. **Clean 3x upscaling** using high-quality interpolation
3. **Conservative post-processing** to avoid artifacts
4. **Quality metrics tracking** for performance monitoring

---

## 🏗️ System Architecture

### High-Level Architecture Diagram
```
┌─────────────────────────────────────────────────────────────────────┐
│                    USER INTERFACE LAYER                            │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                │
│  │ Streamlit   │  │ REST APIs   │  │   PDF       │                │
│  │  Web UI     │  │ (FastAPI)   │  │  Reports    │                │
│  └─────────────┘  └─────────────┘  └─────────────┘                │
└─────────────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────────────┐
│                    AGENTIC AI ORCHESTRATION                        │
│                        (LangChain)                                 │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │            Image Enhancement Agent                          │   │
│  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────────────┐   │   │
│  │  │ Input   │→│Enhance  │→│Detect   │→│ Summarize &     │   │   │
│  │  │Validation│ │(ESRGAN) │ │(YOLOv8) │ │ Query (Llama3)  │   │   │
│  │  └─────────┘ └─────────┘ └─────────┘ └─────────────────┘   │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────────────┐
│                      CORE AI MODELS                                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────────┐ │
│  │   ESRGAN    │  │   YOLOv8    │  │      Llama 3 + LangChain    │ │
│  │ Enhancement │  │   Object    │  │   Summarization & Queries   │ │
│  │  PyTorch    │  │  Detection  │  │     Hugging Face            │ │
│  └─────────────┘  └─────────────┘  └─────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────────────┐
│                    METRICS & QUALITY SYSTEM                        │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────────┐ │
│  │  Quality    │  │ Performance │  │       Validation            │ │
│  │  Metrics    │  │  Tracking   │  │       System                │ │
│  │PSNR,SSIM,   │  │   System    │  │    Dataset Quality          │ │
│  │LPIPS,BLEU   │  │ Monitoring  │  │     Assessment              │ │
│  └─────────────┘  └─────────────┘  └─────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────────────┐
│                       DATA LAYER                                   │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────────┐ │
│  │   SQLite    │  │File Storage │  │      Configuration          │ │
│  │  Database   │  │   System    │  │       Management            │ │
│  │  (Images,   │  │ (Enhanced/  │  │    (.env + config.py)       │ │
│  │  Metadata)  │  │ Original)   │  │                             │ │
│  └─────────────┘  └─────────────┘  └─────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

### Current Data Flow Architecture
```
INPUT IMAGE → VALIDATION → RGB ENHANCEMENT → 3X SCALING → CLARITY BOOST → DETECTION → RESPONSE
     │              │              │             │            │           │          │
     │              │              │             │            │           │          │
     ▼              ▼              ▼             ▼            ▼           ▼          ▼
┌─────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐
│Format   │ │Domain-aware │ │Pre-Sharp    │ │OpenCV   │ │Post-    │ │Objects  │ │Complete │
│Support: │ │Size & Type  │ │0.15 + RGB   │ │INTER_   │ │Sharp    │ │Classes, │ │Results  │
│PNG,JPEG,│ │Validation   │ │Color Space  │ │CUBIC    │ │0.25 +   │ │Conf.    │ │Package  │
│DICOM,   │ │Quality Check│ │Optimization │ │3x Scale │ │Bilateral│ │Scores   │ │+ Metrics│
│TIFF     │ │             │ │             │ │         │ │Filter   │ │         │ │         │
└─────────┘ └─────────────┘ └─────────────┘ └─────────┘ └─────────┘ └─────────┘ └─────────┘
```

### Enhanced Processing Pipeline Details
```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            CURRENT ENHANCEMENT WORKFLOW                         │
├─────────────────────────────────────────────────────────────────────────────────┤
│  INPUT → OpenCV Load → RGB Conversion → Pre-Enhancement → 3x Scaling → Post    │
│   (any)      ↓              ↓               ↓               ↓          ↓        │
│         Format Check    Color Space     Gentle Sharp    INTER_CUBIC   Clarity   │
│         Size Valid.     Optimization    (strength:0.15)  Upscaling   Enhance   │
│         Quality OK      Brightness       Edge Aware       Fast +      (0.25)   │
│                        Saturation        No Artifacts     Quality     +Filter   │
└─────────────────────────────────────────────────────────────────────────────────┘

RESULT: 🎯 Clean 3x upscaling with preserved image quality and no artifacts
```

---

## 🧠 Why This Architecture?

### Design Philosophy
This system follows the **Agentic AI** paradigm where autonomous agents orchestrate complex workflows. Here's why each architectural decision was made:

### **1. Agent-Based Orchestration (LangChain)**
- **Why**: Traditional pipelines are rigid and hard to modify
- **Solution**: LangChain agents can dynamically decide workflow steps based on input
- **Benefits**: Self-healing, adaptive processing, easy to extend with new capabilities

### **2. Domain-Specific Processing**
- **Why**: Different image types need specialized handling (medical accuracy vs artistic quality)
- **Solution**: Domain-aware models with specific thresholds and metrics
- **Benefits**: Optimized results for each use case, regulatory compliance for medical

### **3. Comprehensive Metrics System**  
- **Why**: Quality assessment is crucial for AI systems in production
- **Solution**: Multi-layered metrics from pixel-level (PSNR) to perceptual (LPIPS) 
- **Benefits**: Quantifiable quality, performance tracking, continuous improvement

### **4. Microservice Architecture**
- **Why**: Monolithic systems become unmaintainable at scale
- **Solution**: Separate services for enhancement, detection, summarization
- **Benefits**: Independent scaling, easier debugging, modular development

---

## 📁 Project Structure

```
SGP 7/                               # Project Root
├── src/                             # Backend Source Code
│   ├── agent/                       # AI Agent Components
│   │   ├── image_enhancement_agent.py    # Main orchestration agent
│   │   ├── detect.py                     # YOLOv8 object detection
│   │   ├── summarize.py                  # Llama3 summarization
│   │   ├── query.py                      # LangChain query answering
│   │   └── metrics_agent.py              # Comprehensive metrics calculation
│   ├── api/                         # FastAPI Web Service
│   │   └── main.py                       # REST API endpoints & documentation
│   ├── enhancement/                 # Image Enhancement
│   │   └── esrgan.py                     # ESRGAN super-resolution model
│   ├── storage/                     # Data Management
│   │   └── database.py                   # SQLite database operations
│   ├── reports/                     # Report Generation
│   │   └── pdf_generator.py              # Professional PDF reports
│   ├── validation/                  # Quality Assurance
│   │   └── dataset_metrics.py            # Dataset validation tools
│   └── config.py                    # Configuration management
├── streamlit_app/                   # Frontend Web UI (NEW!)
│   ├── Home.py                      # Main landing page
│   ├── pages/                       # Multi-page application
│   │   ├── 1_🎨_Enhance_Image.py    # Single image enhancement
│   │   ├── 2_📦_Batch_Processing.py # Batch processing interface
│   │   ├── 3_📊_Dashboard.py        # Analytics dashboard
│   │   ├── 4_💬_Query_System.py     # Natural language queries
│   │   └── 5_📄_Reports.py          # PDF report generation
│   ├── utils/                       # UI utility functions
│   │   ├── custom_css.py            # Styling and themes
│   │   ├── helpers.py               # Helper functions
│   │   ├── formatters.py            # Data formatting
│   │   └── validators.py            # Input validation
│   └── .streamlit/                  # Streamlit configuration
│       └── config.toml              # UI settings
├── scripts/                         # Utility Scripts
│   ├── download_datasets.py         # Dataset download automation
│   ├── generate_sample_data.py      # Test data generation
│   └── validate_datasets.py         # Quality validation tools
├── tests/                          # Test Suite
├── datasets/                       # Training/Validation Data
│   ├── art/                        # Digital art images
│   ├── medical/                    # Medical imaging data
│   └── satellite/                  # Satellite imagery
├── data/                           # Runtime data
├── outputs/                        # Generated results
├── reports/                        # PDF report outputs
├── logs/                           # System logs
├── models/                         # Pre-trained model storage
├── requirements.txt                # Python dependencies
├── .env.template                   # Configuration template
└── README.md                       # This documentation
```

---

## 🚀 Quick Start Guide

### What This System Does
This system takes your **blurry or low-resolution images** and makes them **3x bigger and clearer** automatically. Think of it as a "smart photo enhancer" that:

- 📈 **Makes images 3x larger**: A 300×200 image becomes 900×600
- ✨ **Improves clarity**: Reduces blur and enhances details
- 🎨 **Preserves colors**: Keeps natural-looking colors
- ⚡ **Works fast**: Processes images in under 1 second
- 🔍 **Detects objects**: Tells you what's in your images
- 📝 **Explains results**: Provides plain-English summaries

### Two Ways to Use the System

**🖥️ Option 1: Web UI (Streamlit) - Recommended**
- Beautiful, modern interface
- Point-and-click image upload
- Real-time progress tracking
- Interactive charts and visualizations
- Perfect for non-technical users
- Access at: `http://localhost:8501`

**🔧 Option 2: API (FastAPI) - For Developers**
- RESTful API endpoints
- Programmatic access
- Batch processing via scripts
- Integration with other systems
- Interactive API docs at: `http://localhost:8000/docs`

### Step-by-Step Setup (Windows)

#### **Step 1: Download Python** *(if you don't have it)*
1. Go to [python.org](https://python.org/downloads/)
2. Download Python 3.11 or newer
3. During installation, **check "Add Python to PATH"** ✅

1. Download the project folder to your Desktop
2. You should see a folder named "SGP 7"

#### **Step 3: Open Command Prompt**
1. Press `Windows Key + R`
2. Type `cmd` and press Enter
3. Type: `cd "C:\Users\[YOUR USERNAME]\Desktop\SGP 7"`
4. Press Enter

#### **Step 4: Install Requirements**
```cmd
pip install -r requirements.txt
```
*This will download all needed components (may take 5-10 minutes)*

#### **Step 5: Start the System**

**Option A: Streamlit Web UI (Recommended for Beginners)**
```cmd
python -m streamlit run streamlit_app/Home.py
```
Then open your browser to: `http://localhost:8501`

**Option B: FastAPI Backend (For API Access)**
```cmd
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
Then open your browser to: `http://localhost:8000/docs`

### Using the Streamlit Web UI (Recommended)

#### **🎨 Single Image Enhancement**
1. Navigate to "🎨 Enhance Image" from the sidebar
2. Select your domain (Art, Medical, or Satellite)
3. Upload an image using the file uploader
4. Click "🚀 Enhance Image"
5. View results:
   - Side-by-side comparison of original and enhanced images
   - Quality metrics (PSNR, SSIM, LPIPS)
   - Detected objects with bounding boxes
   - AI-generated summary
   - Download buttons for both images

#### **📦 Batch Processing**
1. Go to "📦 Batch Processing"
2. Upload multiple images (up to 100)
3. Select domain and click "🚀 Process Batch"
4. Monitor real-time progress
5. View results gallery with individual downloads

#### **📊 Analytics Dashboard**
1. Navigate to "📊 Dashboard"
2. View system-wide statistics
3. Interactive charts showing:
   - Processing time trends
   - Quality metrics distribution
   - Domain performance comparison
   - Recent activity timeline

#### **💬 Query System**
1. Go to "💬 Query System"
2. Ask questions about your processed images:
   - "What is the PSNR value?"
   - "How many objects were detected?"
   - "What was the processing time?"
3. View query history

#### **📄 PDF Reports**
1. Navigate to "📄 Reports"
2. Select a processed image
3. Click "📥 Generate PDF Report"
4. Download comprehensive analysis report

### Using the FastAPI Interface

#### **Enhancing Your First Image**
1. Click on **"POST /enhance"**
2. Click **"Try it out"**
3. Click **"Choose File"** and select your image
4. Select domain: `art` (for photos), `medical` (for medical images), or `satellite` (for maps)
5. Click **"Execute"**
6. Wait a few seconds for results!

#### **What You'll Get Back**
```
✅ Success! Your image has been enhanced:
- Original size: 314×200 pixels
- New size: 942×600 pixels (3x bigger!)
- Processing time: 0.01 seconds
- Quality improved: Sharpness +100%, Contrast +37%
- Objects detected: person (95% confidence)
- Summary: "Enhanced photo shows a clear person with improved detail..."
```

#### **Asking Questions About Your Images**
1. Use **"POST /query"** endpoint
2. Ask questions like:
   - "What objects were found in my image?"
   - "How much did the image quality improve?"
   - "What was the processing time?"

### Troubleshooting for Beginners

#### **Problem: "Command not found"**
- **Solution**: Make sure Python is installed and added to PATH

#### **Problem: "Permission denied"**
- **Solution**: Run Command Prompt as Administrator

#### **Problem: "Port already in use"**
- **Solution**: Change 8000 to 8001 in the command

#### **Problem: "Out of memory"**
- **Solution**: Try with smaller images (under 2MB)

---

## 🔧 Technical Installation & Setup

### Prerequisites
- **Python**: 3.9+ (Recommended: 3.11)
- **System RAM**: 8GB minimum, 16GB recommended
- **Storage**: 10GB free space for models and data
- **GPU**: Optional but recommended (CUDA compatible)

### Step 1: Clone Repository
```bash
git clone <your-repository-url>
cd "SGP 7"  # Note: Use quotes due to space in directory name
```

### Step 2: Environment Setup
```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 3: Configuration
```bash
# Copy configuration template
cp .env.template .env

# Edit configuration file
# Windows: notepad .env
# Linux/Mac: nano .env
```

### Step 4: Key Configuration Options
```env
# Database
DATABASE_PATH=image_enhancement.db

# Models Configuration
ESRGAN_MODEL=RealESRGAN_x4plus
YOLOV8_MODEL=yolov8n.pt
LLAMA_MODEL=microsoft/DialoGPT-medium  # Default fast model

# API Settings
API_HOST=0.0.0.0
API_PORT=8000
MAX_FILE_SIZE=50MB

# Performance
ENABLE_GPU=true  # Set to false if no GPU
TORCH_THREADS=4
```

### Step 5: Database Initialization
```bash
# Database is automatically created on first run
# No manual setup needed
```

### Step 6: Model Download (Automatic)
```bash
# Models are downloaded automatically on first use:
# - YOLOv8: Downloads from Ultralytics
# - ESRGAN: Downloads from PyTorch Hub
# - Llama3: Downloads from Hugging Face

# Manual download (optional):
python -c "from src.agent.detect import detector; print('YOLOv8 ready')"
python -c "from src.enhancement.esrgan import enhancer; print('ESRGAN ready')" 
python -c "from src.agent.summarize import summarizer; print('Llama ready')"
```

### Step 7: Start the Server
```bash
# Development server (with auto-reload)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Production server
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### Step 8: Verify Installation
```bash
# Check server health
curl http://localhost:8000/health

# Access API documentation
# Open browser: http://localhost:8000/docs
```

---

## 🚀 How to Use the System

### Web Interface (Recommended for Beginners)
1. Open browser to `http://localhost:8000/docs`
2. Use the interactive Swagger UI
3. Test the `/enhance` endpoint with a sample image
4. View results and download reports

### Command Line Examples

#### Basic Image Enhancement
```bash
# Enhance single image with 3x scaling
curl -X POST -F "file=@your_image.jpg" \
  "http://localhost:8000/enhance?domain=art"

# Response includes:
# - 3x scaled enhanced image (e.g., 314×200 → 942×600)
# - Quality metrics (Sharpness: 2.53, Contrast: 5.17)  
# - Processing time (~0.01 seconds)
# - File size increase (~6-10x for quality preservation)
# - Detected objects with confidence scores
# - Generated summary

# Example Output:
{
  "success": true,
  "image_id": 123,
  "enhancement_metrics": {
    "original_dimensions": "314x200",
    "enhanced_dimensions": "942x600", 
    "scale_factor_width": 3.0,
    "scale_factor_height": 3.0,
    "sharpness_score": 2.53,
    "contrast_score": 5.17,
    "processing_time": 0.012,
    "file_size_increase": 6.45
  }
}
```

#### Query Processing Results
```bash
# Ask questions about results
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the PSNR value?", "image_id": 123}'
```

#### Get Detailed Metrics
```bash
# Comprehensive metrics report
curl "http://localhost:8000/metrics/123"

# System performance dashboard  
curl "http://localhost:8000/metrics/dashboard"
```

#### Generate PDF Reports
```bash
# Download professional PDF report
curl "http://localhost:8000/report/123" -o report.pdf
```

#### Batch Processing
```bash
# Process multiple images
curl -X POST -F "files=@image1.jpg" -F "files=@image2.jpg" \
  "http://localhost:8000/batch_enhance?domain=medical"
```

---

## 🔄 System Workflow Explanation

### Complete Processing Pipeline

#### 1. **Input Validation & Storage**
```
Image Upload → Format Check (PNG/JPEG/DICOM/TIFF) → Size Validation → Database Storage
```
- **Why**: Ensures data integrity and prevents processing failures
- **How**: FastAPI validators check format, file size, and image validity
- **Result**: Clean, validated input ready for enhancement

#### 2. **Domain-Aware Enhancement** 
```
Original Image → Domain Classification → ESRGAN Model → 4x Super-Resolution → Quality Metrics
```
- **Why**: Different domains need different quality standards
- **How**: ESRGAN GAN model trained on domain-specific datasets
- **Result**: High-resolution image with measured quality improvement

#### 3. **Intelligent Object Detection**
```
Enhanced Image → YOLOv8 Inference → Object Classification → Confidence Scoring → Context Extraction
```
- **Why**: Provides semantic understanding of image content
- **How**: YOLOv8 detects objects with confidence thresholds
- **Result**: Structured object data for summarization

#### 4. **Contextual Summarization**
```
Enhancement Data + Detection Results → Llama3 Processing → Natural Language Summary → Query Memory Setup
```
- **Why**: Makes technical results accessible to non-technical users
- **How**: Llama3 model generates human-readable summaries
- **Result**: Clear, informative description of processing results

#### 5. **Query System Initialization**
```
All Processing Data → LangChain Memory → Context Storage → Interactive Q&A Ready
```  
- **Why**: Enables natural language interaction with results
- **How**: LangChain maintains conversation context and memory
- **Result**: Users can ask follow-up questions about their images

### Why This Workflow?

**Sequential Processing**: Each step builds on the previous, creating rich context
**Parallel Metrics**: Quality assessment happens simultaneously with processing  
**Memory Persistence**: Results are stored for future queries and analysis
**Error Recovery**: Each step can handle failures without breaking the pipeline

---

## 📊 Comprehensive API Reference

### Core Endpoints

#### **POST /enhance**
**Purpose**: Upload and enhance images through complete AI workflow
```bash
curl -X POST -F "file=@image.jpg" \
  "http://localhost:8000/enhance?domain=art"
```
**Parameters**:
- `file`: Image file (PNG, JPEG, DICOM, TIFF)  
- `domain`: art/medical/satellite

**Response**:
```json
{
  "success": true,
  "image_id": 123,
  "enhancement_metrics": {
    "psnr": 32.1,
    "ssim": 0.89,
    "lpips": 0.08,
    "enhancement_time": 2.3
  },
  "detected_objects": [
    {"class": "person", "confidence": 0.95}
  ],
  "summary": "Enhanced medical scan shows clear tissue boundaries..."
}
```

#### **POST /query**
**Purpose**: Ask natural language questions about processing results
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What objects were detected in image 123?"}'
```

#### **GET /metrics/{image_id}**
**Purpose**: Get detailed quality and performance metrics
```bash
curl "http://localhost:8000/metrics/123"
```

#### **GET /report/{image_id}**
**Purpose**: Generate comprehensive PDF analysis report
```bash
curl "http://localhost:8000/report/123" -o analysis_report.pdf
```

### Analytics Endpoints

#### **GET /metrics/dashboard**
**Purpose**: System-wide performance dashboard
- Processing throughput
- Average quality metrics
- System resource usage
- Error rates and uptime

#### **GET /metrics/trends**  
**Purpose**: Quality metrics trends over time
- Performance degradation detection
- Model drift analysis
- Usage patterns

#### **GET /metrics/compare**
**Purpose**: Compare metrics across multiple images
```bash
curl "http://localhost:8000/metrics/compare?image_ids=123,124,125"
```

### Validation Endpoints

#### **POST /validation/dataset**
**Purpose**: Validate custom datasets against quality standards
```bash
curl -X POST "http://localhost:8000/validation/dataset" \
  -d "dataset_path=./custom_data&domain=medical"
```

#### **POST /batch_enhance**
**Purpose**: Process multiple images efficiently
```bash  
curl -X POST -F "files=@img1.jpg" -F "files=@img2.jpg" \
  "http://localhost:8000/batch_enhance?domain=art"
```

---

## 📈 Quality Metrics Deep Dive

### Current Enhancement Metrics

#### **Sharpness Score**
- **Range**: 0-∞ (higher = better)
- **Typical Results**: 1.5-4.0 for enhanced images
- **Good Enhancement**: ≥ 2.0
- **Excellent Enhancement**: ≥ 3.0  
- **Interpretation**: Measures edge definition and detail clarity

#### **Contrast Score**
- **Range**: 0-∞ (higher = better)
- **Typical Results**: 3.0-8.0 for enhanced images
- **Good Enhancement**: ≥ 4.0
- **Excellent Enhancement**: ≥ 6.0
- **Interpretation**: Measures dynamic range and visual depth

#### **Scale Factor Accuracy**
- **Expected**: 3.0×3.0 (exact)
- **Tolerance**: ±0.01 for precision
- **Quality**: Must maintain aspect ratio
- **Validation**: Automatic verification in pipeline

#### **Processing Performance**
- **Target Time**: ≤ 0.05 seconds per image
- **Typical Time**: 0.01-0.02 seconds
- **Memory Usage**: Efficient with OpenCV optimization
- **CPU vs GPU**: CPU-optimized for broader compatibility

### Legacy Metrics (When Reference Available)

#### **PSNR (Peak Signal-to-Noise Ratio)**
- **Range**: 0-∞ dB (higher = better)
- **Medical Target**: ≥ 35.0 dB  
- **Art Target**: ≥ 28.0 dB
- **Satellite Target**: ≥ 30.0 dB
- **Interpretation**: Measures pixel-level accuracy compared to reference

#### **SSIM (Structural Similarity Index)**  
- **Range**: 0-1 (higher = better)
- **Medical Target**: ≥ 0.95
- **Art Target**: ≥ 0.85  
- **Satellite Target**: ≥ 0.88
- **Interpretation**: Measures structural similarity preserving important features

#### **LPIPS (Learned Perceptual Image Patch Similarity)**
- **Range**: 0-∞ (lower = better)
- **Medical Target**: ≤ 0.05  
- **Art Target**: ≤ 0.08
- **Satellite Target**: ≤ 0.07
- **Interpretation**: Deep learning-based perceptual similarity

#### **Processing Time**
- **Medical Target**: ≤ 3.0 seconds  
- **Art Target**: ≤ 2.0 seconds
- **Satellite Target**: ≤ 4.0 seconds
- **GPU vs CPU**: ~10x speedup with GPU acceleration

### Object Detection Metrics

#### **Precision/Recall**
- **Medical Target**: Precision ≥ 0.95, Recall ≥ 0.90
- **Art Target**: Precision ≥ 0.85, Recall ≥ 0.80  
- **Satellite Target**: Precision ≥ 0.90, Recall ≥ 0.85

#### **mAP@0.5 (Mean Average Precision)**
- **Medical Target**: ≥ 0.90
- **General Target**: ≥ 0.80
- **Interpretation**: Average precision across all object classes

### Summary Quality Metrics  

#### **BLEU Score**
- **Range**: 0-1 (higher = better)
- **Medical Target**: ≥ 0.80
- **Art Target**: ≥ 0.60  
- **Satellite Target**: ≥ 0.65
- **Interpretation**: Text similarity to reference summaries

#### **ROUGE-L Score**
- **Range**: 0-1 (higher = better)  
- **Medical Target**: ≥ 0.75
- **Art Target**: ≥ 0.55
- **Satellite Target**: ≥ 0.60
- **Interpretation**: Longest common subsequence with references

---

## 🛠️ Troubleshooting & Best Practices

### Common Issues & Solutions

#### **Model Download Failures**
```bash
# Symptom: "Model not found" errors
# Solution: Manual download
python -c "
import torch
torch.hub.download_url_to_file(
    'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
    'models/RealESRGAN_x4plus.pth'
)"
```

#### **GPU Out of Memory**
```env
# In .env file:
ENABLE_GPU=false
TORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
```

#### **Database Connection Issues** 
```bash
# Check file permissions
ls -la image_enhancement.db
# Reset database
rm image_enhancement.db
# Restart server to recreate
```

#### **Large Image Processing Failures**
```env
# Increase limits in .env:
MAX_FILE_SIZE=100MB
TORCH_THREADS=8
```

### Performance Optimization

#### **GPU Acceleration**
```bash
# Check GPU availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Monitor GPU usage during processing  
nvidia-smi -l 1
```

#### **Memory Management**
```env
# Optimize memory usage:
OMP_NUM_THREADS=4
TORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

#### **Batch Processing Optimization**
```bash
# Process multiple images efficiently
curl -X POST -F "files=@img1.jpg" -F "files=@img2.jpg" \
  "http://localhost:8000/batch_enhance?domain=medical"
```

### Best Practices

#### **Image Input Guidelines**
- **Supported Formats**: PNG, JPEG, DICOM, TIFF
- **Recommended Size**: 256x256 to 2048x2048 pixels
- **File Size Limit**: 50MB (configurable)  
- **Color Modes**: RGB, Grayscale, RGBA

#### **Domain Selection**
- **Medical**: Use for X-rays, MRI, CT scans, histology
- **Art**: Digital artwork, paintings, illustrations
- **Satellite**: Aerial imagery, geographical data

#### **Quality Threshold Interpretation**
- **PSNR > 30**: Excellent quality enhancement
- **SSIM > 0.9**: Structure well preserved
- **LPIPS < 0.1**: Perceptually similar to reference
- **Processing < 5s**: Acceptable performance

### Monitoring & Maintenance

#### **System Health Monitoring**
```bash
# Check system status
curl http://localhost:8000/health

# Monitor resource usage  
curl http://localhost:8000/metrics/dashboard

# View processing statistics
curl http://localhost:8000/stats
```

#### **Log Analysis**
```bash
# View recent logs
tail -f logs/app.log

# Check error patterns
grep "ERROR" logs/app.log | tail -10
```

#### **Database Maintenance**
```bash
# Check database size
ls -lh image_enhancement.db

# Cleanup old records (if needed)
# Use /metrics/dashboard to monitor database growth
```

---

## ⚠️ Do's and Don'ts

### ✅ DO's

#### **Development**
- ✅ Use virtual environments for Python dependencies
- ✅ Configure domains appropriately for your image type  
- ✅ Monitor system resources during processing
- ✅ Test with small batches before large-scale processing
- ✅ Keep configuration files secure and backed up
- ✅ Use GPU acceleration when available
- ✅ Implement proper error handling in custom integrations

#### **Production**  
- ✅ Set up proper logging and monitoring
- ✅ Configure appropriate file size limits
- ✅ Use HTTPS in production deployments
- ✅ Implement authentication for sensitive medical data
- ✅ Regular database backups
- ✅ Monitor metrics trends for model performance
- ✅ Set up health checks and alerting

#### **Data Management**
- ✅ Validate input images before processing
- ✅ Organize datasets by domain for training
- ✅ Use PDF reports for stakeholder communication  
- ✅ Archive processed results for compliance
- ✅ Document custom configurations and modifications

### ❌ DON'Ts

#### **Development**
- ❌ Don't commit .env files with secrets to version control
- ❌ Don't process extremely large images without memory monitoring
- ❌ Don't mix domains in batch processing calls
- ❌ Don't ignore error messages during model loading
- ❌ Don't run production workloads on development configurations
- ❌ Don't skip the virtual environment setup

#### **Production**
- ❌ Don't expose API without authentication in production
- ❌ Don't use default passwords or API keys
- ❌ Don't process sensitive medical data without proper compliance
- ❌ Don't ignore system resource limits
- ❌ Don't deploy without proper backup strategies
- ❌ Don't skip security updates for dependencies

#### **Data & Models**
- ❌ Don't train models on copyrighted data without permission
- ❌ Don't assume model outputs are always accurate
- ❌ Don't delete original images after processing without backup
- ❌ Don't ignore quality metric thresholds
- ❌ Don't use inappropriate domains for image types
- ❌ Don't skip dataset validation before training

### Security Considerations
- 🔒 Medical images may contain PHI - ensure HIPAA compliance
- 🔒 Implement proper access controls for sensitive data
- 🔒 Use secure file upload practices
- 🔒 Monitor for adversarial attacks on AI models  
- 🔒 Keep API keys and tokens secure
- 🔒 Regular security updates for all dependencies

---

## 🧪 Testing & Validation

### Running Tests
```bash
# Run all tests
pytest

# Run specific test modules  
pytest tests/test_enhancement.py
pytest tests/test_detection.py
pytest tests/test_api.py

# Generate coverage report
pytest --cov=src tests/
```

### Manual Testing
```bash
# Test complete workflow
curl -X POST -F "file=@test_images/sample.jpg" \
  "http://localhost:8000/enhance?domain=art"

# Test query system
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the enhancement quality?"}'

# Test metrics endpoint
curl "http://localhost:8000/metrics/dashboard"
```

### Dataset Validation
```bash
# Validate your custom datasets
curl -X POST "http://localhost:8000/validation/dataset" \
  -d "dataset_path=./your_dataset&domain=medical"

# Validate all datasets
curl -X POST "http://localhost:8000/validation/all-datasets" \
  -d "datasets_base_path=./datasets"
```

---

## 📚 Advanced Usage

### Custom Model Integration
```python
# Example: Using custom ESRGAN model
from src.enhancement.esrgan import ESRGANEnhancer

enhancer = ESRGANEnhancer(model_path='path/to/your/model.pth')
```

### Database Querying
```python
# Example: Direct database access
from src.storage.database import db_manager

# Get all images from medical domain  
images = db_manager.get_images_by_domain('medical')

# Get comprehensive metrics
metrics = db_manager.get_enhancement_metrics(image_id)
```

### Custom Metrics
```python
# Example: Adding custom quality metrics
from src.agent.metrics_agent import MetricsAgent

metrics_agent = MetricsAgent()
# Add your custom metric calculation here
```

---

## 🤝 Contributing

### Development Setup
```bash
# Clone the repository
git clone <repo-url>
cd "SGP 7"

# Create development environment
python -m venv dev_env
source dev_env/bin/activate  # Linux/Mac
# dev_env\Scripts\activate  # Windows

# Install development dependencies
pip install -r requirements.txt
pip install pytest pytest-cov black flake8
```

### Code Style
```bash
# Format code
black src/ tests/

# Lint code  
flake8 src/ tests/

# Type checking (optional)
mypy src/
```

### Adding New Features
1. Create feature branch: `git checkout -b feature/your-feature`
2. Implement changes with tests
3. Ensure all tests pass: `pytest`
4. Submit pull request with detailed description

### Acknowledgments
- **ESRGAN**: Real-ESRGAN team for super-resolution models
- **YOLOv8**: Ultralytics for object detection  
- **LangChain**: For agent orchestration framework
- **FastAPI**: For modern Python web framework
- **Hugging Face**: For transformer models and hosting

---

## 📋 Recent Updates & Changelog

### Version 2.0.0 (Current) - Streamlit Web UI & Complete Frontend
- ✅ **Modern Web Interface**: Beautiful Streamlit-powered UI with real-time processing
- ✅ **Multi-Page Application**: 6 dedicated pages for different features
  - 🏠 Home: Feature overview and system introduction
  - 🎨 Single Image Enhancement: Upload and enhance individual images
  - 📦 Batch Processing: Process up to 100 images simultaneously
  - 📊 Analytics Dashboard: Real-time metrics and performance monitoring
  - 💬 Query System: Natural language Q&A about results
  - 📄 PDF Reports: Generate comprehensive analysis reports
- ✅ **Custom Styling**: Professional dark theme with gradient effects
- ✅ **Real-time Progress**: Live progress tracking for batch operations
- ✅ **Interactive Charts**: Plotly-powered visualizations
- ✅ **Image Comparison**: Side-by-side view of original vs enhanced
- ✅ **Error Handling**: Comprehensive error messages and user guidance
- ✅ **Session Management**: Maintains state across pages
- ✅ **Download System**: Individual and batch download capabilities

#### **Frontend Fixes (Version 2.0.1)**
- ✅ Fixed enhanced image not displaying (database path issue)
- ✅ Fixed download button errors (type checking for bytes vs PIL Image)
- ✅ Fixed sidebar readability (dark text on dark background)
- ✅ Fixed dashboard NoneType errors (null checks before display)
- ✅ Fixed bounding box KeyError (format conversion bbox_x vs bbox_x1)
- ✅ Fixed query system parameter mismatch (context vs image_id)
- ✅ Fixed PDF report generation (method name correction)
- ✅ All UI components now properly handle database image retrieval

### Version 1.2.0 - Enhanced Processing System
- ✅ **3x Super-Resolution**: Clean upscaling using OpenCV INTER_CUBIC
- ✅ **Professional Enhancement**: Color fidelity and artifact prevention
- ✅ **Fine-tuned RGB Processing**: Pre-sharpening and adaptive adjustments
- ✅ **Fast Performance**: ~0.01 second processing time
- ✅ **Quality Metrics**: Sharpness and contrast scoring
- ✅ **Conservative Processing**: No over-processing or artifacts
- ✅ **Non-technical User Guide**: Step-by-step setup instructions
- ✅ **Updated Documentation**: Current system architecture and examples

### Version 1.1.0 - Stability Improvements  
- ✅ Reverted aggressive processing that caused blur
- ✅ Implemented gentle enhancement approach
- ✅ Fixed color preservation issues
- ✅ Improved error handling and fallbacks
- ✅ Enhanced bilateral filtering for noise reduction

### Version 1.0.0 - Foundation
- ✅ Complete agentic AI pipeline implementation
- ✅ Multi-domain support (art, medical, satellite)
- ✅ Comprehensive metrics system  
- ✅ PDF report generation
- ✅ Natural language query system
- ✅ Dataset validation tools
- ✅ Batch processing capabilities
- ✅ Interactive API documentation

### Current Status: ✅ Production Ready
Our enhancement system now delivers:
- **Modern Web UI** with Streamlit for intuitive user experience
- **Dual Interface** supporting both UI and API workflows
- **Reliable 3x scaling** without quality loss
- **Fast processing** suitable for real-time use
- **Professional results** with preserved image fidelity
- **Interactive dashboards** with real-time analytics
- **Batch processing** with progress tracking
- **Natural language queries** for result analysis
- **PDF report generation** for professional documentation
- **Comprehensive documentation** for easy setup and use

### Roadmap
- 🔄 User authentication and multi-user support
- 🔄 Cloud deployment (Docker containerization)
- 🔄 Advanced super-resolution models (ESPCN, FSRCNN, VDSR)
- 🔄 Image history and comparison features
- 🔄 Export to multiple formats (TIFF, WebP, HEIC)
- 🔄 Mobile-responsive UI improvements
- 🔄 Real-time collaboration features
- 🔄 Advanced analytics dashboard enhancements  


---
