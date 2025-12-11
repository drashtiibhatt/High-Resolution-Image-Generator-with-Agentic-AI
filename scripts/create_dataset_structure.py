#!/usr/bin/env python3
"""
Script to create the required dataset directory structure.
"""

import os
import argparse
from pathlib import Path

def create_dataset_structure(base_path: str = "datasets"):
    """Create the standard dataset directory structure."""
    
    base_dir = Path(base_path)
    
    # Domains and splits
    domains = ['art', 'medical', 'satellite']
    splits = ['train', 'val', 'test']
    subdirs = ['low_res', 'high_res', 'labels']
    
    print(f"Creating dataset structure in: {base_dir.absolute()}")
    
    # Create base directory
    base_dir.mkdir(exist_ok=True)
    
    # Create domain directories
    for domain in domains:
        domain_dir = base_dir / domain
        domain_dir.mkdir(exist_ok=True)
        print(f"Created domain directory: {domain_dir}")
        
        # Create split directories
        for split in splits:
            split_dir = domain_dir / split
            split_dir.mkdir(exist_ok=True)
            
            # Create subdirectories
            for subdir in subdirs:
                subdir_path = split_dir / subdir
                subdir_path.mkdir(exist_ok=True)
                print(f"  Created: {subdir_path}")
            
            # Create README for each split
            readme_path = split_dir / "README.md"
            with open(readme_path, 'w') as f:
                f.write(f"# {domain.title()} - {split.title()} Dataset\n\n")
                f.write(f"## Structure\n")
                f.write(f"- `low_res/`: Low-resolution input images\n")
                f.write(f"- `high_res/`: High-resolution ground truth images\n")
                f.write(f"- `labels/`: Object detection labels (YOLO format)\n\n")
                f.write(f"## Usage\n")
                f.write(f"Place your {domain} {split} images in the appropriate directories.\n")
                f.write(f"Ensure image pairs have matching filenames in low_res/ and high_res/.\n")
    
    # Create main dataset README
    main_readme = base_dir / "README.md"
    with open(main_readme, 'w') as f:
        f.write("# Dataset Directory\n\n")
        f.write("This directory contains training, validation, and test datasets for the ")
        f.write("High-Resolution Image Generator across three domains:\n\n")
        f.write("- **art/**: Digital art and natural images\n")
        f.write("- **medical/**: Medical imaging (DICOM, X-rays, MRI, etc.)\n") 
        f.write("- **satellite/**: Satellite and aerial imagery\n\n")
        f.write("## Setup\n")
        f.write("1. Download datasets using `scripts/download_datasets.py`\n")
        f.write("2. Or manually place images in the appropriate directories\n")
        f.write("3. Run `scripts/validate_dataset.py` to verify setup\n\n")
        f.write("See `docs/dataset_setup.md` for detailed instructions.\n")
    
    # Create .gitignore for datasets
    gitignore_path = base_dir / ".gitignore"
    with open(gitignore_path, 'w') as f:
        f.write("# Ignore large dataset files\n")
        f.write("*.jpg\n")
        f.write("*.jpeg\n")
        f.write("*.png\n")
        f.write("*.tiff\n")
        f.write("*.tif\n")
        f.write("*.dcm\n")
        f.write("*.dicom\n")
        f.write("*.nii\n")
        f.write("*.nii.gz\n\n")
        f.write("# Keep structure but ignore large files\n")
        f.write("!README.md\n")
        f.write("!.gitignore\n")
    
    print(f"\n✅ Dataset structure created successfully!")
    print(f"📁 Base directory: {base_dir.absolute()}")
    print(f"📝 Next steps:")
    print(f"   1. Download datasets: python scripts/download_datasets.py")
    print(f"   2. Or manually add your images to the directories")
    print(f"   3. Validate setup: python scripts/validate_dataset.py")

def main():
    parser = argparse.ArgumentParser(description="Create dataset directory structure")
    parser.add_argument(
        "--path", 
        type=str, 
        default="datasets",
        help="Base path for dataset directories (default: datasets)"
    )
    
    args = parser.parse_args()
    create_dataset_structure(args.path)

if __name__ == "__main__":
    main()