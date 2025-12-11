"""
YOLOv8-based object detection module.
Detects objects in enhanced images across digital art, medical imaging, and satellite imagery domains.
"""

from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import io
import os
import logging
from typing import List, Dict, Tuple, Optional
import torch
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class YOLOv8Detector:
    """YOLOv8-based object detection for domain-specific objects."""
    
    def __init__(self, model_name: str = "yolov8n.pt"):
        """
        Initialize YOLOv8 model.
        
        Args:
            model_name: YOLOv8 model variant (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
        """
        self.model_name = model_name
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {self.device}")
        self._load_model()
        
        # Domain-specific class mappings
        self.domain_classes = {
            'art': [
                'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 
                'boat', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 
                'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 
                'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
                'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
                'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife',
                'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli',
                'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
                'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
                'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven',
                'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 
                'scissors', 'teddy bear', 'hair drier', 'toothbrush'
            ],
            'medical': [
                # Medical-specific terms that might be detected as general objects
                'person',  # For patient detection
                'chair', 'bed',  # Medical equipment
                'tv', 'laptop',  # Medical monitors/equipment
                'bottle',  # Medical bottles
                'cup',  # Medical cups
                # Note: Specific medical detection (tumors, organs) requires fine-tuned models
            ],
            'satellite': [
                'car', 'truck', 'bus', 'motorcycle', 'bicycle',  # Vehicles
                'airplane', 'boat',  # Transportation
                'person',  # People detection
                'building', 'house',  # Structures (if detectable)
                # Note: Satellite-specific objects (buildings, roads, vegetation) need specialized models
            ]
        }
    
    def _load_model(self):
        """Load YOLOv8 model with retry logic for corrupted downloads."""
        max_retries = 2
        for attempt in range(max_retries):
            try:
                logger.info(f"Loading YOLOv8 model: {self.model_name} (attempt {attempt + 1}/{max_retries})")
                
                # Remove corrupted model file if it exists
                if os.path.exists(self.model_name) and attempt > 0:
                    logger.info(f"Removing potentially corrupted model file: {self.model_name}")
                    os.remove(self.model_name)
                
                self.model = YOLO(self.model_name)
                self.model.to(self.device)
                logger.info("YOLOv8 model loaded successfully")
                return
                
            except Exception as e:
                logger.error(f"Error loading YOLOv8 model (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    logger.error("Failed to load YOLOv8 model after all retries. Using fallback configuration.")
                    self.model = None
                    return
                else:
                    logger.info("Retrying model download...")
                    import time
                    time.sleep(2)  # Wait before retry
    
    def _preprocess_image(self, image_bytes: bytes) -> np.ndarray:
        """
        Preprocess image from bytes to numpy array.
        
        Args:
            image_bytes: Raw image bytes
            
        Returns:
            Image as numpy array
        """
        try:
            # Convert bytes to PIL Image
            image_pil = Image.open(io.BytesIO(image_bytes))
            
            # Convert to RGB if needed
            if image_pil.mode != 'RGB':
                image_pil = image_pil.convert('RGB')
            
            # Convert to numpy array
            image_np = np.array(image_pil)
            
            return image_np
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            raise
    
    def calculate_detection_metrics(self, detections: List[Dict], 
                                   ground_truth: Optional[List[Dict]] = None,
                                   processing_time: float = 0.0) -> Dict:
        """
        Calculate detection performance metrics.
        
        Args:
            detections: List of detected objects
            ground_truth: Optional ground truth annotations
            processing_time: Time taken for detection
            
        Returns:
            Dictionary with detection metrics
        """
        metrics = {
            'num_detections': len(detections),
            'processing_time': round(processing_time, 3),
            'avg_confidence': 0.0,
            'high_confidence_count': 0,
            'low_confidence_count': 0
        }
        
        if detections:
            confidences = [d['confidence'] for d in detections]
            metrics['avg_confidence'] = round(np.mean(confidences), 3)
            metrics['max_confidence'] = round(max(confidences), 3)
            metrics['min_confidence'] = round(min(confidences), 3)
            metrics['high_confidence_count'] = len([c for c in confidences if c > 0.8])
            metrics['low_confidence_count'] = len([c for c in confidences if c < 0.5])
            
            # Class distribution
            class_counts = {}
            for detection in detections:
                class_name = detection['class_name']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
            metrics['class_distribution'] = class_counts
        
        # Calculate precision, recall, F1 if ground truth is available
        if ground_truth is not None:
            precision, recall, f1, iou_avg = self._calculate_precision_recall(
                detections, ground_truth
            )
            metrics.update({
                'precision': round(precision, 4) if precision is not None else None,
                'recall': round(recall, 4) if recall is not None else None,
                'f1_score': round(f1, 4) if f1 is not None else None,
                'avg_iou': round(iou_avg, 4) if iou_avg is not None else None
            })
        
        return metrics
    
    def _calculate_precision_recall(self, detections: List[Dict], 
                                   ground_truth: List[Dict],
                                   iou_threshold: float = 0.5) -> Tuple[float, float, float, float]:
        """
        Calculate precision, recall, F1 score, and average IoU.
        
        Args:
            detections: List of detected objects
            ground_truth: List of ground truth objects
            iou_threshold: IoU threshold for considering a detection as correct
            
        Returns:
            Tuple of (precision, recall, f1_score, avg_iou)
        """
        if not detections and not ground_truth:
            return 1.0, 1.0, 1.0, 1.0
        
        if not detections:
            return 0.0, 0.0, 0.0, 0.0
        
        if not ground_truth:
            return 0.0, 1.0, 0.0, 0.0
        
        try:
            true_positives = 0
            ious = []
            matched_gt = set()
            
            # For each detection, find best matching ground truth
            for detection in detections:
                best_iou = 0
                best_gt_idx = -1
                
                for gt_idx, gt in enumerate(ground_truth):
                    if gt_idx in matched_gt:
                        continue
                    
                    # Calculate IoU if classes match
                    if detection['class_name'] == gt.get('class_name', detection['class_name']):
                        iou = self._calculate_iou(
                            detection['bbox_x'], detection['bbox_y'],
                            detection['bbox_width'], detection['bbox_height'],
                            gt.get('bbox_x', 0), gt.get('bbox_y', 0),
                            gt.get('bbox_width', 1), gt.get('bbox_height', 1)
                        )
                        
                        if iou > best_iou:
                            best_iou = iou
                            best_gt_idx = gt_idx
                
                # Check if detection is a true positive
                if best_iou > iou_threshold:
                    true_positives += 1
                    matched_gt.add(best_gt_idx)
                    ious.append(best_iou)
            
            false_positives = len(detections) - true_positives
            false_negatives = len(ground_truth) - true_positives
            
            # Calculate metrics
            precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
            recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            avg_iou = np.mean(ious) if ious else 0
            
            return precision, recall, f1, avg_iou
            
        except Exception as e:
            logger.warning(f"Error calculating precision/recall: {e}")
            return None, None, None, None
    
    def _calculate_iou(self, x1: int, y1: int, w1: int, h1: int,
                      x2: int, y2: int, w2: int, h2: int) -> float:
        """
        Calculate Intersection over Union (IoU) of two bounding boxes.
        
        Args:
            x1, y1, w1, h1: First bounding box (x, y, width, height)
            x2, y2, w2, h2: Second bounding box (x, y, width, height)
            
        Returns:
            IoU value between 0 and 1
        """
        # Calculate intersection coordinates
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        # Check if there's an intersection
        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0
        
        # Calculate intersection area
        intersection = (xi2 - xi1) * (yi2 - yi1)
        
        # Calculate union area
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection
        
        # Calculate IoU
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def detect_objects(self, image_bytes: bytes, 
                      domain: str = 'art', 
                      confidence_threshold: float = 0.5) -> List[Dict]:
        """
        Detect objects in image using YOLOv8.
        
        Args:
            image_bytes: Input image bytes
            domain: Domain type ('art', 'medical', 'satellite')
            confidence_threshold: Minimum confidence for detection
            
        Returns:
            List of detected objects with class_name, confidence, and bbox
        """
        start_time = time.time()
        
        try:
            # Check if model is available
            if self.model is None:
                logger.warning("YOLOv8 model not available. Returning empty detection results.")
                return []
            
            # Preprocess image
            image_np = self._preprocess_image(image_bytes)
            logger.info(f"Detecting objects in {domain} domain image")
            
            # Run detection
            results = self.model(image_np, conf=confidence_threshold)
            
            detected_objects = []
            
            # Process results
            for result in results:
                boxes = result.boxes
                
                if boxes is not None:
                    for box in boxes:
                        # Get detection data
                        confidence = float(box.conf.item())
                        class_id = int(box.cls.item())
                        class_name = self.model.names[class_id]
                        
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        bbox_x = int(x1)
                        bbox_y = int(y1)
                        bbox_width = int(x2 - x1)
                        bbox_height = int(y2 - y1)
                        
                        # Filter by domain-specific classes
                        domain_classes = self.domain_classes.get(domain, self.domain_classes['art'])
                        
                        if class_name in domain_classes:
                            detected_objects.append({
                                'class_name': class_name,
                                'confidence': round(confidence, 3),
                                'bbox_x': bbox_x,
                                'bbox_y': bbox_y,
                                'bbox_width': bbox_width,
                                'bbox_height': bbox_height
                            })
            
            processing_time = time.time() - start_time
            
            logger.info(f"Detected {len(detected_objects)} objects in {processing_time:.3f} seconds")
            
            # Log detected objects
            for obj in detected_objects:
                logger.info(f"  - {obj['class_name']}: {obj['confidence']:.3f}")
            
            # Add processing time to each detection for tracking
            for obj in detected_objects:
                obj['detection_time'] = processing_time
            
            return detected_objects
            
        except Exception as e:
            logger.error(f"Error during object detection: {e}")
            raise
    
    def detect_with_metrics(self, image_bytes: bytes,
                           domain: str = 'art',
                           confidence_threshold: float = 0.5,
                           ground_truth: Optional[List[Dict]] = None) -> Tuple[List[Dict], Dict]:
        """
        Detect objects and calculate comprehensive metrics.
        
        Args:
            image_bytes: Input image bytes
            domain: Domain type
            confidence_threshold: Minimum confidence for detection
            ground_truth: Optional ground truth for accuracy metrics
            
        Returns:
            Tuple of (detected_objects, metrics_dict)
        """
        start_time = time.time()
        
        try:
            # Get detections
            detected_objects = self.detect_objects(image_bytes, domain, confidence_threshold)
            
            processing_time = time.time() - start_time
            
            # Calculate comprehensive metrics
            metrics = self.calculate_detection_metrics(
                detections=detected_objects,
                ground_truth=ground_truth,
                processing_time=processing_time
            )
            
            # Add domain-specific information
            metrics['domain'] = domain
            metrics['confidence_threshold'] = confidence_threshold
            metrics['model_used'] = self.model_name
            
            return detected_objects, metrics
            
        except Exception as e:
            logger.error(f"Error during detection with metrics: {e}")
            raise
    
    def detect_with_visualization(self, image_bytes: bytes, 
                                domain: str = 'art',
                                confidence_threshold: float = 0.5) -> Tuple[List[Dict], bytes]:
        """
        Detect objects and return both results and visualization.
        
        Args:
            image_bytes: Input image bytes
            domain: Domain type
            confidence_threshold: Minimum confidence for detection
            
        Returns:
            Tuple of (detected_objects, visualized_image_bytes)
        """
        try:
            # Get detections
            detected_objects = self.detect_objects(image_bytes, domain, confidence_threshold)
            
            # Create visualization
            image_np = self._preprocess_image(image_bytes)
            visualized_image = self._draw_detections(image_np, detected_objects)
            
            # Convert back to bytes
            visualized_pil = Image.fromarray(visualized_image)
            output_buffer = io.BytesIO()
            visualized_pil.save(output_buffer, format='PNG')
            visualized_bytes = output_buffer.getvalue()
            
            return detected_objects, visualized_bytes
            
        except Exception as e:
            logger.error(f"Error during detection with visualization: {e}")
            raise
    
    def _draw_detections(self, image: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw bounding boxes and labels on image.
        
        Args:
            image: Input image as numpy array
            detections: List of detected objects
            
        Returns:
            Image with drawn detections
        """
        image_copy = image.copy()
        
        for detection in detections:
            x = detection['bbox_x']
            y = detection['bbox_y']
            w = detection['bbox_width']
            h = detection['bbox_height']
            class_name = detection['class_name']
            confidence = detection['confidence']
            
            # Draw bounding box
            cv2.rectangle(image_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image_copy, (x, y - label_size[1] - 5), 
                         (x + label_size[0], y), (0, 255, 0), -1)
            cv2.putText(image_copy, label, (x, y - 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        return image_copy
    
    def get_detection_summary(self, detections: List[Dict], domain: str) -> str:
        """
        Generate a summary of detected objects.
        
        Args:
            detections: List of detected objects
            domain: Domain type
            
        Returns:
            Summary string
        """
        if not detections:
            return f"No objects detected in the {domain} image."
        
        # Count objects by class
        object_counts = {}
        for detection in detections:
            class_name = detection['class_name']
            object_counts[class_name] = object_counts.get(class_name, 0) + 1
        
        # Generate summary
        summary_parts = []
        for class_name, count in object_counts.items():
            if count == 1:
                summary_parts.append(f"1 {class_name}")
            else:
                summary_parts.append(f"{count} {class_name}s")
        
        if len(summary_parts) == 1:
            summary = f"Detected {summary_parts[0]}"
        elif len(summary_parts) == 2:
            summary = f"Detected {summary_parts[0]} and {summary_parts[1]}"
        else:
            summary = f"Detected {', '.join(summary_parts[:-1])}, and {summary_parts[-1]}"
        
        # Add domain context
        domain_context = {
            'art': "in the digital artwork",
            'medical': "in the medical image", 
            'satellite': "in the satellite imagery"
        }
        
        summary += f" {domain_context.get(domain, 'in the image')}."
        
        # Add confidence information
        avg_confidence = sum(d['confidence'] for d in detections) / len(detections)
        summary += f" Average detection confidence: {avg_confidence:.2f}."
        
        return summary
    
    def get_domain_specific_confidence_threshold(self, domain: str) -> float:
        """
        Get recommended confidence threshold for domain.
        
        Args:
            domain: Domain type
            
        Returns:
            Recommended confidence threshold
        """
        domain_thresholds = {
            'medical': 0.8,  # Higher threshold for medical accuracy
            'art': 0.5,      # Standard threshold for general objects
            'satellite': 0.6  # Moderate threshold for satellite objects
        }
        
        return domain_thresholds.get(domain, 0.5)
    
    def validate_detections(self, detections: List[Dict], 
                           domain: str,
                           min_confidence: float = 0.3,
                           max_detections: int = 100) -> List[Dict]:
        """
        Validate and filter detections based on domain requirements.
        
        Args:
            detections: List of detected objects
            domain: Domain type
            min_confidence: Minimum confidence to keep
            max_detections: Maximum number of detections to keep
            
        Returns:
            Validated and filtered detections
        """
        # Filter by confidence
        valid_detections = [
            det for det in detections 
            if det['confidence'] >= min_confidence
        ]
        
        # Sort by confidence and limit count
        valid_detections.sort(key=lambda x: x['confidence'], reverse=True)
        valid_detections = valid_detections[:max_detections]
        
        # Domain-specific validation
        if domain == 'medical':
            # For medical images, prefer higher confidence detections
            valid_detections = [
                det for det in valid_detections
                if det['confidence'] >= 0.7
            ]
        
        logger.info(f"Validated {len(valid_detections)} detections out of {len(detections)} for {domain} domain")
        
        return valid_detections
    
    def fine_tune_for_domain(self, domain: str, dataset_path: str, epochs: int = 100):
        """
        Fine-tune YOLOv8 for domain-specific datasets.
        
        Args:
            domain: Domain type ('medical', 'satellite')
            dataset_path: Path to domain-specific dataset
            epochs: Number of training epochs
            
        Note:
            This would be used with datasets like MONAI for medical or custom satellite datasets.
            Requires properly formatted YOLO dataset structure.
        """
        try:
            logger.info(f"Fine-tuning YOLOv8 for {domain} domain")
            
            # Fine-tune the model
            results = self.model.train(
                data=dataset_path,
                epochs=epochs,
                imgsz=640,
                device=self.device
            )
            
            logger.info(f"Fine-tuning completed for {domain} domain")
            return results
            
        except Exception as e:
            logger.error(f"Error during fine-tuning: {e}")
            raise


# Global detector instance
detector = YOLOv8Detector()