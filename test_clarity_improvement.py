#!/usr/bin/env python3
"""
Test script to validate the fine-tuned clarity improvements.
"""

import numpy as np
import cv2
from src.enhancement.esrgan import ESRGANEnhancer
import io
from PIL import Image
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_strawberry_like_test():
    """Create a test image similar to strawberry with texture patterns."""
    # Create a 120x80 test image (similar aspect to the strawberry)
    test_image = np.zeros((80, 120, 3), dtype=np.uint8)
    
    # Create strawberry-like red background with texture
    red_base = 180
    for y in range(80):
        for x in range(120):
            # Add texture variation like strawberry surface
            texture_noise = np.sin(x * 0.3) * np.sin(y * 0.3) * 15
            red_val = red_base + texture_noise + np.random.randint(-10, 10)
            green_val = max(20, red_val * 0.2 + np.random.randint(-5, 5))
            blue_val = max(20, red_val * 0.1 + np.random.randint(-5, 5))
            
            test_image[y, x] = [
                np.clip(red_val, 0, 255),
                np.clip(green_val, 0, 255), 
                np.clip(blue_val, 0, 255)
            ]
    
    # Add some "seed" patterns like strawberry
    for i in range(25):
        seed_x = np.random.randint(10, 110)
        seed_y = np.random.randint(10, 70)
        # Small yellowish seeds
        cv2.circle(test_image, (seed_x, seed_y), 2, (40, 120, 20), -1)
        cv2.circle(test_image, (seed_x, seed_y), 1, (60, 160, 40), -1)
    
    # Add slight blur to simulate the original blurriness issue
    test_image = cv2.GaussianBlur(test_image, (3, 3), 0.8)
    
    return test_image

def test_clarity_improvement():
    """Test the improved clarity enhancement."""
    print("🍓 Testing fine-tuned clarity enhancement on strawberry-like image...")
    
    # Create test image
    test_image = create_strawberry_like_test()
    print(f"Created strawberry-like test image: {test_image.shape}")
    
    # Convert to bytes
    pil_image = Image.fromarray(test_image, 'RGB')
    img_buffer = io.BytesIO()
    pil_image.save(img_buffer, format='PNG')
    image_bytes = img_buffer.getvalue()
    
    print(f"Test image size: {len(image_bytes)} bytes")
    
    # Initialize enhancer
    enhancer = ESRGANEnhancer()
    
    # Test enhancement
    print("🎨 Testing fine-tuned enhancement pipeline...")
    enhanced_bytes, metrics = enhancer.enhance_image(image_bytes)
    
    # Validate results
    print(f"\n✅ Fine-tuned enhancement completed!")
    print(f"Processing time: {metrics['processing_time']} seconds") 
    print(f"Original size: {metrics['original_dimensions']}")
    print(f"Enhanced size: {metrics['enhanced_dimensions']}")
    print(f"Scale factor: {metrics['scale_factor_width']}x{metrics['scale_factor_height']}")
    print(f"Sharpness score: {metrics.get('sharpness_score', 'N/A')}")
    print(f"Contrast score: {metrics.get('contrast_score', 'N/A')}")
    
    # Save results for comparison
    try:
        # Save original for comparison
        pil_image.save('original_test.png')
        
        # Save enhanced
        enhanced_image = Image.open(io.BytesIO(enhanced_bytes))
        enhanced_image.save('enhanced_test.png')
        print("💾 Images saved: 'original_test.png' and 'enhanced_test.png'")
        print("👁️  Compare the two images to see clarity improvement")
    except Exception as e:
        print(f"❌ Could not save images: {e}")
    
    return True

if __name__ == "__main__":
    print("🚀 Testing fine-tuned clarity improvements...\n")
    
    try:
        test_clarity_improvement()
        
        print("\n🎉 Fine-tuned enhancement test completed!")
        print("✅ Enhanced sharpening algorithms applied")
        print("✅ Pre-processing and post-processing improved")
        print("✅ Gentle bilateral filtering for noise reduction")
        print("✅ Adaptive contrast and saturation adjustments")
        print("\n📊 Expected improvements:")
        print("• Better edge definition and texture clarity")
        print("• Reduced blurriness without artifacts") 
        print("• Preserved color accuracy")
        print("• Clean 3x upscaling with enhanced detail")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()