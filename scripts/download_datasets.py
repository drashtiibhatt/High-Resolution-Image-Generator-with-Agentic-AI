#!/usr/bin/env python3
"""
Script to download and prepare datasets for the High-Resolution Image Generator.
Downloads popular datasets for art, medical, and satellite domains.
"""

import os
import argparse
import requests
import zipfile
import tarfile
from pathlib import Path
from urllib.parse import urlparse
import shutil
import json

# Dataset URLs and information
DATASETS = {
    'art': {
        'div2k': {
            'name': 'DIV2K Super-Resolution Dataset',
            'url': 'https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip',
            'description': 'High-quality images for super-resolution training',
            'size': '3.2GB',
            'files': ['DIV2K_train_HR.zip'],
            'extract_to': 'high_res'
        },
        'coco_sample': {
            'name': 'COCO Sample Dataset (100 images)',
            'url': 'http://images.cocodataset.org/zips/val2017.zip',
            'description': 'Sample from COCO validation set for object detection',
            'size': '1GB',
            'files': ['val2017.zip'],
            'extract_to': 'high_res'
        }
    },
    'medical': {
        'chest_xray_sample': {
            'name': 'Sample Chest X-ray Dataset',
            'url': 'https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/download',
            'description': 'Sample chest X-ray images (requires Kaggle API)',
            'size': '1.1GB',
            'files': ['chest-xray-pneumonia.zip'],
            'extract_to': 'high_res'
        }
    },
    'satellite': {
        'sample_satellite': {
            'name': 'Sample Satellite Images',
            'url': None,  # Will generate sample data
            'description': 'Generated sample satellite-like images',
            'size': '50MB',
            'files': [],
            'extract_to': 'high_res'
        }
    }
}

def download_file(url, filepath, desc="Downloading"):
    """Download a file with progress bar."""
    try:
        import tqdm
        
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 8192
        
        with open(filepath, 'wb') as f, tqdm.tqdm(
            desc=desc,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=block_size):
                size = f.write(chunk)
                pbar.update(size)
        
        return True
        
    except ImportError:
        # Fallback without progress bar
        print(f"Downloading {desc}...")
        response = requests.get(url)
        response.raise_for_status()
        
        with open(filepath, 'wb') as f:
            f.write(response.content)
        
        return True
        
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return False

def extract_archive(archive_path, extract_to):
    """Extract zip or tar archive."""
    try:
        if archive_path.suffix.lower() == '.zip':
            with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
        
        elif archive_path.suffix.lower() in ['.tar', '.gz', '.bz2']:
            with tarfile.open(archive_path, 'r:*') as tar_ref:
                tar_ref.extractall(extract_to)
        
        else:
            print(f"Unsupported archive format: {archive_path.suffix}")
            return False
        
        print(f"Extracted {archive_path.name} to {extract_to}")
        return True
        
    except Exception as e:
        print(f"Error extracting {archive_path}: {e}")
        return False

def prepare_div2k_dataset(extract_dir, target_dir):
    """Prepare DIV2K dataset by organizing files and creating low-res versions."""
    from PIL import Image
    
    print("Preparing DIV2K dataset...")
    
    # Find extracted images
    hr_dir = target_dir / "high_res"
    lr_dir = target_dir / "low_res"
    hr_dir.mkdir(exist_ok=True)
    lr_dir.mkdir(exist_ok=True)
    
    # Look for DIV2K images in extracted directory
    div2k_images = list(extract_dir.glob("**/DIV2K_train_HR/*.png"))
    if not div2k_images:
        div2k_images = list(extract_dir.glob("**/*.png"))
    
    print(f"Found {len(div2k_images)} high-resolution images")
    
    # Process first 100 images for sample dataset
    for i, img_path in enumerate(div2k_images[:100]):
        try:
            # Load and resize image
            with Image.open(img_path) as img:
                # Save high-res version
                hr_filename = f"div2k_{i:03d}.png"
                hr_path = hr_dir / hr_filename
                
                # Resize to reasonable size if too large
                if img.size[0] > 1024 or img.size[1] > 1024:
                    img.thumbnail((1024, 1024), Image.LANCZOS)
                
                img.save(hr_path)
                
                # Create low-res version (4x downsampling)
                lr_size = (img.size[0] // 4, img.size[1] // 4)
                lr_img = img.resize(lr_size, Image.LANCZOS)
                lr_img = lr_img.resize(img.size, Image.LANCZOS)  # Upscale back
                
                lr_path = lr_dir / hr_filename
                lr_img.save(lr_path)
            
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1} images...")
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

def prepare_coco_dataset(extract_dir, target_dir):
    """Prepare COCO dataset sample."""
    from PIL import Image
    
    print("Preparing COCO dataset sample...")
    
    hr_dir = target_dir / "high_res"
    lr_dir = target_dir / "low_res"
    labels_dir = target_dir / "labels"
    
    hr_dir.mkdir(exist_ok=True)
    lr_dir.mkdir(exist_ok=True)
    labels_dir.mkdir(exist_ok=True)
    
    # Find COCO images
    coco_images = list(extract_dir.glob("**/*.jpg"))
    print(f"Found {len(coco_images)} COCO images")
    
    # Process first 50 images
    for i, img_path in enumerate(coco_images[:50]):
        try:
            with Image.open(img_path) as img:
                # Convert to RGB if needed
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize to standard size
                img = img.resize((512, 512), Image.LANCZOS)
                
                # Save high-res version
                hr_filename = f"coco_{i:03d}.png"
                hr_path = hr_dir / hr_filename
                img.save(hr_path)
                
                # Create low-res version
                lr_img = img.resize((128, 128), Image.LANCZOS)
                lr_img = lr_img.resize((512, 512), Image.LANCZOS)
                
                lr_path = lr_dir / hr_filename
                lr_img.save(lr_path)
                
                # Create dummy label file
                label_path = labels_dir / f"coco_{i:03d}.txt"
                with open(label_path, 'w') as f:
                    # Dummy bounding box (center of image)
                    f.write("0 0.5 0.5 0.3 0.3\n")  # class_id center_x center_y width height
            
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1} images...")
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

def download_dataset(domain, dataset_name, base_path="datasets"):
    """Download and prepare a specific dataset."""
    if domain not in DATASETS:
        print(f"Unknown domain: {domain}")
        return False
    
    if dataset_name not in DATASETS[domain]:
        print(f"Unknown dataset: {dataset_name} for domain {domain}")
        return False
    
    dataset_info = DATASETS[domain][dataset_name]
    
    print(f"\n📦 Downloading {dataset_info['name']}")
    print(f"   Domain: {domain}")
    print(f"   Description: {dataset_info['description']}")
    print(f"   Size: {dataset_info['size']}")
    
    # Create directories
    base_dir = Path(base_path)
    domain_dir = base_dir / domain
    download_dir = domain_dir / "downloads"
    extract_dir = domain_dir / "extracted"
    train_dir = domain_dir / "train"
    
    download_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(exist_ok=True)
    train_dir.mkdir(exist_ok=True)
    
    # Handle special cases
    if dataset_name == 'sample_satellite':
        # Generate sample satellite data instead of downloading
        print("Generating sample satellite data...")
        from .generate_sample_data import create_sample_satellite_image, create_low_res_version
        
        hr_dir = train_dir / "high_res"
        lr_dir = train_dir / "low_res"
        hr_dir.mkdir(exist_ok=True)
        lr_dir.mkdir(exist_ok=True)
        
        for i in range(50):
            img = create_sample_satellite_image((512, 384))
            hr_path = hr_dir / f"satellite_{i:03d}.png"
            img.save(hr_path)
            
            lr_img = create_low_res_version(img, 4)
            lr_path = lr_dir / f"satellite_{i:03d}.png"
            lr_img.save(lr_path)
        
        print("✅ Sample satellite dataset generated")
        return True
    
    # Download files
    if dataset_info['url']:
        url = dataset_info['url']
        filename = Path(urlparse(url).path).name
        
        if not filename:
            filename = f"{dataset_name}.zip"
        
        download_path = download_dir / filename
        
        if not download_path.exists():
            if not download_file(url, download_path, f"Downloading {dataset_info['name']}"):
                return False
        else:
            print(f"File already exists: {download_path}")
        
        # Extract archive
        if not extract_archive(download_path, extract_dir):
            return False
        
        # Prepare dataset based on type
        if dataset_name == 'div2k':
            prepare_div2k_dataset(extract_dir, train_dir)
        elif dataset_name == 'coco_sample':
            prepare_coco_dataset(extract_dir, train_dir)
        else:
            print(f"No specific preparation for {dataset_name}")
    
    print(f"✅ Dataset {dataset_name} prepared successfully")
    return True

def list_available_datasets():
    """List all available datasets."""
    print("\n📋 Available Datasets:")
    print("=" * 50)
    
    for domain, datasets in DATASETS.items():
        print(f"\n🔹 {domain.upper()} Domain:")
        for dataset_name, info in datasets.items():
            print(f"   {dataset_name}:")
            print(f"     Name: {info['name']}")
            print(f"     Description: {info['description']}")
            print(f"     Size: {info['size']}")
            print()

def setup_kaggle_api():
    """Instructions for setting up Kaggle API."""
    print("\n🔑 Kaggle API Setup:")
    print("Some datasets require Kaggle API access.")
    print("1. Install: pip install kaggle")
    print("2. Get API key from: https://www.kaggle.com/account")
    print("3. Place kaggle.json in ~/.kaggle/ or C:\\Users\\<username>\\.kaggle\\")
    print("4. Set permissions: chmod 600 ~/.kaggle/kaggle.json")

def main():
    parser = argparse.ArgumentParser(description="Download datasets for image enhancement")
    parser.add_argument(
        "--domain",
        type=str,
        choices=['art', 'medical', 'satellite'],
        help="Domain to download dataset for"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        help="Specific dataset to download"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available datasets"
    )
    parser.add_argument(
        "--path",
        type=str,
        default="datasets",
        help="Base path for datasets (default: datasets)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all available sample datasets"
    )
    
    args = parser.parse_args()
    
    if args.list:
        list_available_datasets()
        setup_kaggle_api()
        return
    
    if args.all:
        # Download sample datasets for all domains
        success_count = 0
        total_count = 0
        
        for domain in ['art', 'satellite']:  # Skip medical for now (requires Kaggle)
            for dataset_name in DATASETS[domain]:
                total_count += 1
                if dataset_name in ['div2k', 'sample_satellite']:  # Skip large downloads
                    if download_dataset(domain, dataset_name, args.path):
                        success_count += 1
        
        print(f"\n📊 Downloaded {success_count}/{total_count} datasets successfully")
        return
    
    if not args.domain or not args.dataset:
        print("Please specify --domain and --dataset, or use --list to see options")
        parser.print_help()
        return
    
    success = download_dataset(args.domain, args.dataset, args.path)
    
    if success:
        print(f"\n✅ Setup complete!")
        print(f"🧪 Validate with: python scripts/validate_dataset.py --domain {args.domain}")
    else:
        print(f"\n❌ Download failed for {args.domain}/{args.dataset}")

if __name__ == "__main__":
    main()