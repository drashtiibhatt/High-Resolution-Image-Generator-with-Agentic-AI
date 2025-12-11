# AI Image Enhancement System - Streamlit Frontend

## 🎨 Overview

This is the **Streamlit-based frontend** for the AI Image Enhancement System. It provides a modern, user-friendly interface for enhancing images using advanced AI algorithms.

## ✨ Features

- **🎨 Single Image Enhancement**: Upload and enhance individual images with real-time processing
- **📦 Batch Processing**: Process up to 100 images simultaneously with progress tracking
- **📊 Analytics Dashboard**: View system-wide statistics and metrics trends
- **💬 Query System**: Ask natural language questions about your processed images
- **📄 PDF Reports**: Generate professional PDF reports with comprehensive analysis
- **🔍 Object Detection**: Visualize detected objects with bounding boxes
- **📈 Quality Metrics**: View PSNR, SSIM, LPIPS, and other quality indicators

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- All dependencies from `requirements.txt` installed

### Installation

1. **Install dependencies** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the application**:

   **Option A: Using the batch file (Windows)**
   ```bash
   run_streamlit.bat
   ```

   **Option B: Using command line**
   ```bash
   streamlit run streamlit_app/Home.py
   ```

3. **Access the app**:
   - Open your browser to: `http://localhost:8501`
   - The app should open automatically

## 📁 Project Structure

```
streamlit_app/
├── Home.py                    # Main entry point
├── pages/                     # Multi-page app
│   ├── 1_🎨_Enhance_Image.py  # Single image enhancement
│   ├── 2_📦_Batch_Processing.py # Batch processing
│   ├── 3_📊_Dashboard.py      # Analytics dashboard
│   ├── 4_💬_Query_System.py   # Query interface
│   └── 5_📄_Reports.py        # Report generation
├── utils/                     # Utility modules
│   ├── formatters.py          # Data formatting functions
│   ├── validators.py          # Input validation
│   ├── helpers.py             # Helper functions
│   └── custom_css.py          # Styling
└── README.md                  # This file
```

## 🎯 Usage Guide

### 1. Enhance a Single Image

1. Navigate to **"🎨 Enhance Image"** from the sidebar
2. Select your domain (Art, Medical, or Satellite)
3. Upload an image (PNG, JPEG, TIFF, DICOM)
4. Click **"Enhance Image"**
5. View results with:
   - Side-by-side comparison
   - Quality metrics
   - Detected objects
   - AI-generated summary
6. Download enhanced image or generate PDF report

### 2. Batch Processing

1. Go to **"📦 Batch Processing"**
2. Select domain for all images
3. Upload multiple images (up to 100)
4. Click **"Process Batch"**
5. Monitor real-time progress
6. View results in gallery
7. Download individual or all images

### 3. View Analytics

1. Open **"📊 Dashboard"**
2. View system statistics:
   - Total images processed
   - Average processing time
   - Success rate
   - Quality metrics trends
3. Filter by time range and domain
4. Analyze performance over time

### 4. Ask Questions

1. Navigate to **"💬 Query System"**
2. Type your question or click example queries
3. Get AI-powered answers about:
   - Quality metrics
   - Processing times
   - Detected objects
   - System statistics
4. View query history

### 5. Generate Reports

1. Go to **"📄 Reports"**
2. Choose report type:
   - Single image report
   - Batch report
   - Analytics report
3. Configure report options
4. Generate and download PDF

## ⚙️ Configuration

### Theme Customization

Edit `.streamlit/config.toml` to customize colors and appearance:

```toml
[theme]
primaryColor = "#2563EB"       # Main theme color
backgroundColor = "#FFFFFF"     # Background color
secondaryBackgroundColor = "#F8FAFC"  # Card backgrounds
textColor = "#1E293B"          # Text color
font = "sans serif"            # Font family
```

### Port Configuration

Change the default port (8501) in `.streamlit/config.toml`:

```toml
[server]
port = 8501  # Change to your preferred port
```

## 🎨 Supported Domains

### 🎨 Digital Art
- **Best for**: Artwork, paintings, illustrations, digital designs
- **Target Metrics**: PSNR ≥ 28 dB, SSIM ≥ 0.90

### 🏥 Medical Imaging
- **Best for**: X-rays, MRI, CT scans, histology
- **Target Metrics**: PSNR ≥ 35 dB, SSIM ≥ 0.95

### 🛰️ Satellite Imagery
- **Best for**: Aerial photos, geographical data
- **Target Metrics**: PSNR ≥ 30 dB, SSIM ≥ 0.88

## 📊 Quality Metrics Explained

- **PSNR** (Peak Signal-to-Noise Ratio): Higher is better. Measures pixel-level accuracy.
- **SSIM** (Structural Similarity Index): 0-1 scale. Measures structural similarity.
- **LPIPS** (Learned Perceptual Image Patch Similarity): Lower is better. Perceptual quality.
- **Processing Time**: Total time taken to enhance the image.

## 🔧 Troubleshooting

### App won't start
- Check that all dependencies are installed: `pip install -r requirements.txt`
- Verify Python version: `python --version` (should be 3.9+)

### Port already in use
- Change the port in `.streamlit/config.toml`
- Or kill the process using port 8501

### Slow processing
- Large images take longer to process
- Consider using smaller images or reducing batch size

### Can't see processed images
- Make sure to complete the enhancement process
- Check that images are stored in session state

## 🆘 Support

For issues or questions:
1. Check the documentation in the main README.md
2. Review the troubleshooting section above
3. Examine the console output for error messages

## 📝 Version

**Version**: 1.0.0
**Built with**: Streamlit 1.28+, Python 3.9+

## 🎉 Features Coming Soon

- ✨ Image comparison slider
- 📊 Advanced analytics charts
- 🎨 Custom report templates
- 💾 Image history management
- 🔄 Real-time processing status
- 📱 Mobile-responsive improvements
