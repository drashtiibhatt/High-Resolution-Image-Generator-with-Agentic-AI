# Dataset Setup Guide

## Overview
This guide explains how to set up datasets for training and testing the High-Resolution Image Generator across three domains: digital art, medical imaging, and satellite imagery.

## Dataset Structure
The system expects datasets to be organized in the following structure:

```
datasets/
├── art/
│   ├── train/
│   │   ├── low_res/     # Low-resolution training images
│   │   ├── high_res/    # High-resolution ground truth images
│   │   └── labels/      # Object detection labels (YOLO format)
│   ├── val/
│   │   ├── low_res/
│   │   ├── high_res/
│   │   └── labels/
│   └── test/
│       ├── low_res/
│       ├── high_res/
│       └── labels/
├── medical/
│   ├── train/
│   │   ├── low_res/     # Low-resolution medical images
│   │   ├── high_res/    # High-resolution ground truth
│   │   └── labels/      # Medical annotation labels
│   ├── val/
│   └── test/
└── satellite/
    ├── train/
    │   ├── low_res/     # Low-resolution satellite images
    │   ├── high_res/    # High-resolution ground truth
    │   └── labels/      # Geospatial object labels
    ├── val/
    └── test/
```

## Recommended Datasets

### Digital Art Domain
1. **DIV2K Dataset** (Super-Resolution)
   - Source: https://data.vision.ee.ethz.ch/cvl/DIV2K/
   - Description: High-quality images for super-resolution
   - Usage: Training ESRGAN for art enhancement

2. **COCO Dataset** (Object Detection)
   - Source: https://cocodataset.org/
   - Description: Common objects in natural images
   - Usage: Training YOLOv8 for art object detection

3. **Flickr-Faces-HQ (FFHQ)**
   - Source: https://github.com/NVlabs/ffhq-dataset
   - Description: High-quality face images
   - Usage: Portrait enhancement training

### Medical Imaging Domain
1. **MONAI Datasets**
   - Source: https://monai.io/datasets.html
   - Description: Medical imaging datasets
   - Usage: Medical image enhancement and organ detection

2. **NIH Chest X-ray Dataset**
   - Source: https://www.nih.gov/news-events/news-releases/nih-clinical-center-provides-one-largest-publicly-available-chest-x-ray-datasets-scientific-community
   - Description: Chest X-ray images with pathology labels
   - Usage: Medical image enhancement

3. **Brain Tumor Dataset**
   - Source: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
   - Description: MRI brain scans with tumor annotations
   - Usage: Medical object detection

### Satellite Imagery Domain
1. **Sentinel-2 Dataset**
   - Source: https://scihub.copernicus.eu/dhus/
   - Description: High-resolution satellite imagery
   - Usage: Satellite image enhancement

2. **xView Dataset**
   - Source: http://xviewdataset.org/
   - Description: Satellite imagery with object detection labels
   - Usage: Satellite object detection training

3. **SpaceNet Dataset**
   - Source: https://spacenet.ai/datasets/
   - Description: High-resolution satellite imagery with building footprints
   - Usage: Infrastructure detection

## Dataset Preparation Scripts

### Automatic Dataset Download
Use the provided script to download and prepare datasets:

```bash
python scripts/download_datasets.py --domain art --dataset div2k
python scripts/download_datasets.py --domain medical --dataset monai
python scripts/download_datasets.py --domain satellite --dataset sentinel2
```

### Manual Dataset Setup
1. **Create directory structure**:
   ```bash
   python scripts/create_dataset_structure.py
   ```

2. **Prepare images**:
   - Place high-resolution images in `high_res/` folders
   - Generate low-resolution versions in `low_res/` folders
   - Create annotation labels in `labels/` folders

### Data Preprocessing
Preprocess datasets for training:

```bash
# Generate low-res versions from high-res images
python scripts/generate_lowres.py --domain art --input datasets/art/train/high_res --output datasets/art/train/low_res --scale 4

# Validate dataset integrity
python scripts/validate_dataset.py --domain art

# Generate sample data for testing
python scripts/generate_sample_data.py --count 50
```

## Dataset Configuration

### Environment Variables
Configure dataset paths in `.env`:

```env
# Dataset paths
ART_DATASET_PATH=datasets/art/
MEDICAL_DATASET_PATH=datasets/medical/
SATELLITE_DATASET_PATH=datasets/satellite/

# Training paths
ART_TRAIN_IMAGES=datasets/art/train/
MEDICAL_TRAIN_IMAGES=datasets/medical/train/
SATELLITE_TRAIN_IMAGES=datasets/satellite/train/
```

### Custom Dataset Integration
To use custom datasets:

1. **Organize data** according to the expected structure
2. **Update paths** in `.env` file
3. **Validate format** using validation scripts
4. **Test loading** with sample scripts

## Data Formats

### Image Formats
- **Digital Art**: PNG, JPEG (8-bit, RGB)
- **Medical**: DICOM, NIfTI, PNG (16-bit support)
- **Satellite**: TIFF, GeoTIFF, PNG (multi-channel support)

### Label Formats
- **YOLO Format**: `class_id center_x center_y width height`
- **COCO Format**: JSON annotations for complex objects
- **Medical**: DICOM-SEG for medical segmentations

### Naming Conventions
- **Paired Images**: Same filename in low_res/ and high_res/
- **Labels**: Same base filename with .txt extension
- **Example**: 
  - `image_001.png` (low_res)
  - `image_001.png` (high_res) 
  - `image_001.txt` (labels)

## Dataset Statistics

### Recommended Sizes
- **Training Set**: 1000+ image pairs per domain
- **Validation Set**: 200+ image pairs per domain  
- **Test Set**: 100+ image pairs per domain

### Quality Requirements
- **Resolution**: High-res images ≥ 512x512 pixels
- **Aspect Ratio**: Consistent within domain
- **Quality**: No compression artifacts in ground truth

## Data Augmentation
The system includes built-in augmentation:
- Random crops and scaling
- Color space adjustments
- Rotation and flipping
- Noise addition for robustness

## Usage Examples

### Training with Custom Dataset
```python
from src.agent.detect import YOLOv8Detector

# Fine-tune YOLOv8 for medical domain
detector = YOLOv8Detector()
detector.fine_tune_for_domain(
    domain='medical',
    dataset_path='datasets/medical/train',
    epochs=100
)
```

### Testing with Validation Set
```python
from src.agent.image_enhancement_agent import image_agent

# Test on validation images
results = image_agent.process_batch_images([
    {
        'image_bytes': open('datasets/art/val/low_res/test.png', 'rb').read(),
        'filename': 'test.png',
        'domain': 'art',
        'format_type': 'PNG'
    }
])
```

## Troubleshooting

### Common Issues
1. **Missing Images**: Check file paths and permissions
2. **Format Errors**: Validate image formats and bit depth
3. **Memory Issues**: Reduce batch size or image resolution
4. **Label Mismatches**: Ensure label files match image names

### Validation Commands
```bash
# Check dataset structure
python scripts/validate_dataset.py --check-structure

# Verify image-label pairs
python scripts/validate_dataset.py --check-pairs

# Test data loading
python scripts/test_dataloader.py --domain art --batch-size 4
```

## License and Attribution
Ensure compliance with dataset licenses:
- **Academic Use**: Most research datasets allow academic use
- **Commercial Use**: Check commercial licensing requirements
- **Attribution**: Include proper citations for published datasets
- **Privacy**: Ensure medical data complies with HIPAA/GDPR

For questions about dataset setup, refer to the troubleshooting section or create an issue in the project repository.