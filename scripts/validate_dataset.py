#!/usr/bin/env python3
"""
Script to validate dataset structure and integrity.
Checks for missing files, format issues, and data consistency.
"""

import os
import argparse
from pathlib import Path
from PIL import Image
import json
from collections import defaultdict

def validate_structure(base_path="datasets"):
    """Validate that the dataset directory structure is correct."""
    base_dir = Path(base_path)
    
    if not base_dir.exists():
        return False, f"Dataset directory {base_dir} doesn't exist"
    
    domains = ['art', 'medical', 'satellite']
    splits = ['train', 'val', 'test']
    subdirs = ['low_res', 'high_res', 'labels']
    
    missing_dirs = []
    
    for domain in domains:
        domain_dir = base_dir / domain
        if not domain_dir.exists():
            missing_dirs.append(str(domain_dir))
            continue
            
        for split in splits:
            split_dir = domain_dir / split
            if not split_dir.exists():
                missing_dirs.append(str(split_dir))
                continue
                
            for subdir in subdirs:
                subdir_path = split_dir / subdir
                if not subdir_path.exists():
                    missing_dirs.append(str(subdir_path))
    
    if missing_dirs:
        return False, f"Missing directories: {missing_dirs}"
    
    return True, "Directory structure is valid"

def validate_image_pairs(base_path="datasets", domain=None):
    """Validate that low_res and high_res images are properly paired."""
    base_dir = Path(base_path)
    domains = [domain] if domain else ['art', 'medical', 'satellite']
    splits = ['train', 'val', 'test']
    
    issues = []
    stats = defaultdict(lambda: defaultdict(int))
    
    for domain_name in domains:
        domain_dir = base_dir / domain_name
        if not domain_dir.exists():
            continue
            
        for split in splits:
            low_res_dir = domain_dir / split / "low_res"
            high_res_dir = domain_dir / split / "high_res"
            labels_dir = domain_dir / split / "labels"
            
            if not all([low_res_dir.exists(), high_res_dir.exists()]):
                continue
            
            # Get all image files
            low_res_files = set(f.stem for f in low_res_dir.glob("*.png") | low_res_dir.glob("*.jpg") | low_res_dir.glob("*.jpeg"))
            high_res_files = set(f.stem for f in high_res_dir.glob("*.png") | high_res_dir.glob("*.jpg") | high_res_dir.glob("*.jpeg"))
            label_files = set(f.stem for f in labels_dir.glob("*.txt")) if labels_dir.exists() else set()
            
            # Check for missing pairs
            missing_high_res = low_res_files - high_res_files
            missing_low_res = high_res_files - low_res_files
            missing_labels = low_res_files - label_files
            
            if missing_high_res:
                issues.append(f"{domain_name}/{split}: Missing high_res images: {list(missing_high_res)}")
            
            if missing_low_res:
                issues.append(f"{domain_name}/{split}: Missing low_res images: {list(missing_low_res)}")
            
            if missing_labels:
                issues.append(f"{domain_name}/{split}: Missing label files: {list(missing_labels)}")
            
            # Update statistics
            stats[domain_name][f"{split}_pairs"] = len(low_res_files & high_res_files)
            stats[domain_name][f"{split}_labels"] = len(label_files)
    
    return issues, dict(stats)

def validate_image_formats(base_path="datasets", domain=None):
    """Validate image file formats and properties."""
    base_dir = Path(base_path)
    domains = [domain] if domain else ['art', 'medical', 'satellite']
    splits = ['train', 'val', 'test']
    
    issues = []
    format_stats = defaultdict(lambda: defaultdict(int))
    
    for domain_name in domains:
        domain_dir = base_dir / domain_name
        if not domain_dir.exists():
            continue
        
        for split in splits:
            for res_type in ['low_res', 'high_res']:
                res_dir = domain_dir / split / res_type
                if not res_dir.exists():
                    continue
                
                # Check each image file
                image_files = list(res_dir.glob("*.png")) + list(res_dir.glob("*.jpg")) + list(res_dir.glob("*.jpeg"))
                
                for img_path in image_files:
                    try:
                        with Image.open(img_path) as img:
                            # Validate image can be opened
                            img.verify()
                            
                            # Re-open for property checking (verify() closes the image)
                            with Image.open(img_path) as img:
                                format_stats[domain_name][f"{res_type}_format_{img.format}"] += 1
                                format_stats[domain_name][f"{res_type}_mode_{img.mode}"] += 1
                                format_stats[domain_name][f"{res_type}_size_{img.size[0]}x{img.size[1]}"] += 1
                                
                                # Check for reasonable size constraints
                                if img.size[0] < 32 or img.size[1] < 32:
                                    issues.append(f"{img_path}: Image too small ({img.size[0]}x{img.size[1]})")
                                
                                if img.size[0] > 4096 or img.size[1] > 4096:
                                    issues.append(f"{img_path}: Image very large ({img.size[0]}x{img.size[1]})")
                    
                    except Exception as e:
                        issues.append(f"{img_path}: Invalid image file - {str(e)}")
    
    return issues, dict(format_stats)

def validate_labels(base_path="datasets", domain=None):
    """Validate YOLO format label files."""
    base_dir = Path(base_path)
    domains = [domain] if domain else ['art', 'medical', 'satellite']
    splits = ['train', 'val', 'test']
    
    issues = []
    label_stats = defaultdict(lambda: defaultdict(int))
    
    for domain_name in domains:
        domain_dir = base_dir / domain_name
        if not domain_dir.exists():
            continue
        
        for split in splits:
            labels_dir = domain_dir / split / "labels"
            if not labels_dir.exists():
                continue
            
            label_files = list(labels_dir.glob("*.txt"))
            
            for label_path in label_files:
                try:
                    with open(label_path, 'r') as f:
                        lines = f.readlines()
                    
                    label_stats[domain_name][f"{split}_label_files"] += 1
                    
                    for line_num, line in enumerate(lines, 1):
                        line = line.strip()
                        if not line:
                            continue
                        
                        parts = line.split()
                        if len(parts) != 5:
                            issues.append(f"{label_path}:{line_num}: Invalid format - expected 5 values, got {len(parts)}")
                            continue
                        
                        try:
                            class_id = int(parts[0])
                            center_x, center_y, width, height = map(float, parts[1:])
                            
                            # Validate normalized coordinates (0-1 range)
                            if not (0 <= center_x <= 1):
                                issues.append(f"{label_path}:{line_num}: center_x out of range: {center_x}")
                            if not (0 <= center_y <= 1):
                                issues.append(f"{label_path}:{line_num}: center_y out of range: {center_y}")
                            if not (0 < width <= 1):
                                issues.append(f"{label_path}:{line_num}: width out of range: {width}")
                            if not (0 < height <= 1):
                                issues.append(f"{label_path}:{line_num}: height out of range: {height}")
                            
                            label_stats[domain_name][f"{split}_objects"] += 1
                            label_stats[domain_name][f"{split}_class_{class_id}"] += 1
                            
                        except ValueError as e:
                            issues.append(f"{label_path}:{line_num}: Invalid number format - {str(e)}")
                
                except Exception as e:
                    issues.append(f"{label_path}: Error reading file - {str(e)}")
    
    return issues, dict(label_stats)

def generate_report(base_path="datasets", domain=None):
    """Generate comprehensive validation report."""
    print("🔍 Dataset Validation Report")
    print("=" * 50)
    
    # Structure validation
    print("\n📁 Directory Structure:")
    structure_valid, structure_msg = validate_structure(base_path)
    if structure_valid:
        print("✅", structure_msg)
    else:
        print("❌", structure_msg)
    
    if not structure_valid:
        print("\n💡 Run 'python scripts/create_dataset_structure.py' to create the structure")
        return
    
    # Image pair validation
    print("\n🖼️  Image Pairs:")
    pair_issues, pair_stats = validate_image_pairs(base_path, domain)
    if pair_issues:
        print("❌ Issues found:")
        for issue in pair_issues[:10]:  # Show first 10 issues
            print(f"   - {issue}")
        if len(pair_issues) > 10:
            print(f"   ... and {len(pair_issues) - 10} more issues")
    else:
        print("✅ All image pairs are properly matched")
    
    # Image format validation
    print("\n🎨 Image Formats:")
    format_issues, format_stats = validate_image_formats(base_path, domain)
    if format_issues:
        print("❌ Issues found:")
        for issue in format_issues[:5]:  # Show first 5 issues
            print(f"   - {issue}")
        if len(format_issues) > 5:
            print(f"   ... and {len(format_issues) - 5} more issues")
    else:
        print("✅ All images have valid formats")
    
    # Label validation
    print("\n🏷️  Labels:")
    label_issues, label_stats = validate_labels(base_path, domain)
    if label_issues:
        print("❌ Issues found:")
        for issue in label_issues[:5]:  # Show first 5 issues
            print(f"   - {issue}")
        if len(label_issues) > 5:
            print(f"   ... and {len(label_issues) - 5} more issues")
    else:
        print("✅ All labels have valid YOLO format")
    
    # Statistics summary
    print("\n📊 Dataset Statistics:")
    if pair_stats:
        for domain_name, stats in pair_stats.items():
            print(f"\n  {domain_name.title()} Domain:")
            for stat_name, count in stats.items():
                print(f"    {stat_name}: {count}")
    
    # Overall status
    total_issues = len(pair_issues) + len(format_issues) + len(label_issues)
    
    print(f"\n📈 Validation Summary:")
    print(f"   Total issues found: {total_issues}")
    
    if total_issues == 0:
        print("✅ Dataset validation passed! Ready for training.")
    elif total_issues < 10:
        print("⚠️  Minor issues found. Dataset mostly ready.")
    else:
        print("❌ Major issues found. Please fix before training.")
    
    return total_issues == 0

def main():
    parser = argparse.ArgumentParser(description="Validate dataset structure and integrity")
    parser.add_argument(
        "--path",
        type=str,
        default="datasets",
        help="Base path for dataset directories (default: datasets)"
    )
    parser.add_argument(
        "--domain",
        type=str,
        choices=['art', 'medical', 'satellite'],
        help="Validate specific domain only"
    )
    parser.add_argument(
        "--check-structure",
        action="store_true",
        help="Only check directory structure"
    )
    parser.add_argument(
        "--check-pairs",
        action="store_true",
        help="Only check image-label pairs"
    )
    
    args = parser.parse_args()
    
    if args.check_structure:
        valid, msg = validate_structure(args.path)
        print("✅" if valid else "❌", msg)
    elif args.check_pairs:
        issues, stats = validate_image_pairs(args.path, args.domain)
        if issues:
            for issue in issues:
                print("❌", issue)
        else:
            print("✅ All image pairs are valid")
    else:
        generate_report(args.path, args.domain)

if __name__ == "__main__":
    main()