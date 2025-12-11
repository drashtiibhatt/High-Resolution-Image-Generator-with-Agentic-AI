#!/usr/bin/env python3
"""
Script to generate sample dataset for testing and development.
Creates synthetic images for all three domains.
"""

import os
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random
import json

def create_sample_art_image(size=(128, 128)):
    """Create a sample art-style image."""
    # Create colorful gradient background
    image = Image.new('RGB', size)
    draw = ImageDraw.Draw(image)
    
    # Random gradient colors
    colors = [
        (255, 100, 100),  # Red
        (100, 255, 100),  # Green  
        (100, 100, 255),  # Blue
        (255, 255, 100),  # Yellow
        (255, 100, 255),  # Magenta
        (100, 255, 255),  # Cyan
    ]
    
    # Draw gradient background
    for y in range(size[1]):
        color_ratio = y / size[1]
        color1 = random.choice(colors)
        color2 = random.choice(colors)
        
        # Interpolate between colors
        r = int(color1[0] * (1 - color_ratio) + color2[0] * color_ratio)
        g = int(color1[1] * (1 - color_ratio) + color2[1] * color_ratio)
        b = int(color1[2] * (1 - color_ratio) + color2[2] * color_ratio)
        
        draw.line([(0, y), (size[0], y)], fill=(r, g, b))
    
    # Add some geometric shapes
    num_shapes = random.randint(3, 8)
    for _ in range(num_shapes):
        shape_type = random.choice(['rectangle', 'ellipse', 'polygon'])
        color = random.choice(colors)
        
        if shape_type == 'rectangle':
            x1, y1 = random.randint(0, size[0]//2), random.randint(0, size[1]//2)
            x2, y2 = x1 + random.randint(20, size[0]//3), y1 + random.randint(20, size[1]//3)
            draw.rectangle([x1, y1, x2, y2], fill=color, outline='white')
        
        elif shape_type == 'ellipse':
            x1, y1 = random.randint(0, size[0]//2), random.randint(0, size[1]//2)
            x2, y2 = x1 + random.randint(20, size[0]//3), y1 + random.randint(20, size[1]//3)
            draw.ellipse([x1, y1, x2, y2], fill=color, outline='white')
    
    return image

def create_sample_medical_image(size=(256, 256)):
    """Create a sample medical-style image (simulated X-ray/MRI)."""
    # Create grayscale medical-looking image
    image = Image.new('L', size, color=20)  # Dark background
    draw = ImageDraw.Draw(image)
    
    # Draw anatomical-like structures
    center_x, center_y = size[0] // 2, size[1] // 2
    
    # Draw main organ-like shape (oval)
    organ_width = size[0] // 3
    organ_height = size[1] // 2
    draw.ellipse([
        center_x - organ_width, center_y - organ_height,
        center_x + organ_width, center_y + organ_height
    ], fill=150, outline=200)
    
    # Add some internal structures
    for _ in range(random.randint(3, 6)):
        x = center_x + random.randint(-organ_width//2, organ_width//2)
        y = center_y + random.randint(-organ_height//2, organ_height//2)
        radius = random.randint(10, 30)
        intensity = random.randint(80, 180)
        
        draw.ellipse([x-radius, y-radius, x+radius, y+radius], fill=intensity)
    
    # Add some noise for realism
    pixels = list(image.getdata())
    noisy_pixels = []
    for pixel in pixels:
        noise = random.randint(-10, 10)
        new_pixel = max(0, min(255, pixel + noise))
        noisy_pixels.append(new_pixel)
    
    image.putdata(noisy_pixels)
    
    # Convert back to RGB
    return image.convert('RGB')

def create_sample_satellite_image(size=(320, 240)):
    """Create a sample satellite-style image."""
    # Create earth-tones image
    image = Image.new('RGB', size)
    draw = ImageDraw.Draw(image)
    
    # Earth tone colors
    terrain_colors = [
        (139, 119, 101),  # Brown (soil)
        (107, 142, 35),   # Olive (vegetation) 
        (34, 139, 34),    # Forest green
        (70, 130, 180),   # Steel blue (water)
        (210, 180, 140),  # Tan (sand)
        (128, 128, 128),  # Gray (urban)
    ]
    
    # Create terrain patches
    patch_size = 40
    for x in range(0, size[0], patch_size):
        for y in range(0, size[1], patch_size):
            color = random.choice(terrain_colors)
            # Add some variation
            r = max(0, min(255, color[0] + random.randint(-20, 20)))
            g = max(0, min(255, color[1] + random.randint(-20, 20)))
            b = max(0, min(255, color[2] + random.randint(-20, 20)))
            
            draw.rectangle([x, y, x+patch_size, y+patch_size], fill=(r, g, b))
    
    # Add some linear features (roads, rivers)
    for _ in range(random.randint(2, 5)):
        start_x = random.randint(0, size[0])
        start_y = random.randint(0, size[1])
        end_x = random.randint(0, size[0])
        end_y = random.randint(0, size[1])
        
        # Roads (gray) or rivers (blue)
        if random.random() > 0.5:
            color = (105, 105, 105)  # Gray road
        else:
            color = (30, 144, 255)   # Blue river
        
        draw.line([(start_x, start_y), (end_x, end_y)], fill=color, width=3)
    
    # Add some rectangular structures (buildings)
    for _ in range(random.randint(5, 15)):
        x1 = random.randint(0, size[0] - 20)
        y1 = random.randint(0, size[1] - 20)
        x2 = x1 + random.randint(5, 15)
        y2 = y1 + random.randint(5, 15)
        
        building_color = (169, 169, 169)  # Gray building
        draw.rectangle([x1, y1, x2, y2], fill=building_color, outline='white')
    
    return image

def generate_yolo_labels(image_size, domain, num_objects=None):
    """Generate YOLO format labels for sample images."""
    if num_objects is None:
        num_objects = random.randint(1, 5)
    
    # Domain-specific object classes
    domain_classes = {
        'art': ['person', 'car', 'tree', 'building', 'animal'],
        'medical': ['organ', 'lesion', 'bone', 'tissue', 'implant'],
        'satellite': ['building', 'vehicle', 'road', 'water', 'vegetation']
    }
    
    classes = domain_classes.get(domain, domain_classes['art'])
    labels = []
    
    for _ in range(num_objects):
        # Random object class
        class_id = random.randint(0, len(classes) - 1)
        
        # Random bounding box (normalized coordinates)
        center_x = random.uniform(0.1, 0.9)
        center_y = random.uniform(0.1, 0.9)
        width = random.uniform(0.05, 0.3)
        height = random.uniform(0.05, 0.3)
        
        # Ensure box stays within image bounds
        width = min(width, 2 * center_x, 2 * (1 - center_x))
        height = min(height, 2 * center_y, 2 * (1 - center_y))
        
        labels.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")
    
    return labels

def create_low_res_version(high_res_image, scale_factor=4):
    """Create low-resolution version by downsampling."""
    original_size = high_res_image.size
    low_res_size = (original_size[0] // scale_factor, original_size[1] // scale_factor)
    
    # Downsample then upsample to create degraded version
    low_res = high_res_image.resize(low_res_size, Image.LANCZOS)
    degraded = low_res.resize(original_size, Image.LANCZOS)
    
    return degraded

def generate_sample_data(base_path="datasets", count=10):
    """Generate sample data for all domains."""
    base_dir = Path(base_path)
    
    if not base_dir.exists():
        print(f"Dataset directory {base_dir} doesn't exist. Run create_dataset_structure.py first.")
        return
    
    domains = ['art', 'medical', 'satellite']
    splits = ['train', 'val', 'test']
    
    # Distribution across splits
    split_ratios = {'train': 0.7, 'val': 0.2, 'test': 0.1}
    
    print(f"Generating {count} sample images per domain...")
    
    for domain in domains:
        print(f"\n📁 Processing {domain} domain...")
        
        # Generate function for domain
        if domain == 'art':
            generate_func = create_sample_art_image
            image_size = (256, 256)
        elif domain == 'medical':
            generate_func = create_sample_medical_image
            image_size = (256, 256)
        else:  # satellite
            generate_func = create_sample_satellite_image
            image_size = (320, 240)
        
        # Generate images for each split
        for split in splits:
            split_count = max(1, int(count * split_ratios[split]))
            split_dir = base_dir / domain / split
            
            print(f"  Generating {split_count} images for {split} split...")
            
            for i in range(split_count):
                # Generate high-res image
                high_res_image = generate_func(image_size)
                
                # Create low-res version
                low_res_image = create_low_res_version(high_res_image)
                
                # Generate labels
                labels = generate_yolo_labels(image_size, domain)
                
                # Save files
                filename = f"sample_{domain}_{i:03d}"
                
                # Save images
                high_res_path = split_dir / "high_res" / f"{filename}.png"
                low_res_path = split_dir / "low_res" / f"{filename}.png"
                labels_path = split_dir / "labels" / f"{filename}.txt"
                
                high_res_image.save(high_res_path)
                low_res_image.save(low_res_path)
                
                # Save labels
                with open(labels_path, 'w') as f:
                    f.write('\n'.join(labels))
                
                if (i + 1) % 5 == 0:
                    print(f"    Generated {i + 1}/{split_count} images...")
    
    print(f"\n✅ Sample data generation completed!")
    print(f"📊 Generated {count} samples per domain across train/val/test splits")
    print(f"🧪 Test the setup with: python scripts/validate_dataset.py")

def main():
    parser = argparse.ArgumentParser(description="Generate sample dataset")
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Number of sample images to generate per domain (default: 10)"
    )
    parser.add_argument(
        "--path",
        type=str,
        default="datasets",
        help="Base path for dataset directories (default: datasets)"
    )
    
    args = parser.parse_args()
    generate_sample_data(args.path, args.count)

if __name__ == "__main__":
    main()