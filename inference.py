"""
Inference Module for Digital Inspector
Detects objects on new documents with background class filtering
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
from pdf2image import convert_from_path
from ultralytics import YOLO

from utils import setup_logging, load_config


class DocumentDetector:
    """
    Class for detecting objects on documents
    """
    
    def __init__(self, model_path: str, config_path: str = "config.yaml"):
        """
        Initialize DocumentDetector
        
        Args:
            model_path: Path to trained YOLO model
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)
        self.logger = setup_logging()
        
        # Load model
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model = YOLO(model_path)
        self.logger.info(f"Model loaded from: {model_path}")
        
        # Inference parameters
        self.conf_threshold = self.config['inference']['conf_threshold']
        self.iou_threshold = self.config['inference']['iou_threshold']
        self.target_classes = self.config['inference']['target_classes']  # [0, 1, 2]
        
        # Visualization colors (BGR)
        self.colors = self.config['inference']['colors']
        
        # Class mapping
        self.class_mapping = self.config['classes']
        
        # Output directory
        self.output_dir = self.config['paths']['inference_output']
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.logger.info(f"Confidence threshold: {self.conf_threshold}")
        self.logger.info(f"Target classes: {self.target_classes}")
    
    
    def convert_pdf_to_image(self, pdf_path: str, dpi: int = 300) -> List[np.ndarray]:
        """
        Convert PDF to images
        
        Args:
            pdf_path: Path to PDF file
            dpi: DPI for conversion
            
        Returns:
            List of images as numpy arrays
        """
        try:
            images = convert_from_path(pdf_path, dpi=dpi)
            image_arrays = [cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR) for img in images]
            return image_arrays
        except Exception as e:
            self.logger.error(f"Error converting PDF {pdf_path}: {e}")
            return []
    
    
    def detect_on_image(self, image: np.ndarray) -> Tuple[List[Dict], np.ndarray]:
        """
        Detect objects on a single image
        
        Args:
            image: Image as numpy array (BGR)
            
        Returns:
            Tuple of (filtered_detections, detection_counts)
        """
        # Run inference
        results = self.model(image, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)[0]
        
        # Filter detections: keep only target classes (0, 1, 2)
        filtered_detections = []
        detection_counts = {name: 0 for name in self.class_mapping.values()}
        
        if results.boxes is not None:
            for box in results.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
                
                # Filter: only keep classes 0, 1, 2 (ignore class 3 - background)
                if class_id in self.target_classes:
                    class_name = self.class_mapping.get(class_id, 'unknown')
                    
                    detection = {
                        'class_id': class_id,
                        'class_name': class_name,
                        'confidence': confidence,
                        'bbox': xyxy.tolist(),  # [x1, y1, x2, y2]
                    }
                    
                    filtered_detections.append(detection)
                    detection_counts[class_name] += 1
        
        return filtered_detections, detection_counts
    
    
    def visualize_detections(self, 
                            image: np.ndarray, 
                            detections: List[Dict],
                            show_labels: bool = True,
                            line_thickness: int = 2) -> np.ndarray:
        """
        Draw bounding boxes on image
        
        Args:
            image: Image as numpy array
            detections: List of detection dictionaries
            show_labels: Whether to show class labels
            line_thickness: Thickness of bounding box lines
            
        Returns:
            Image with drawn bounding boxes
        """
        annotated_image = image.copy()
        
        for detection in detections:
            class_name = detection['class_name']
            confidence = detection['confidence']
            bbox = detection['bbox']  # [x1, y1, x2, y2]
            
            x1, y1, x2, y2 = map(int, bbox)
            
            # Get color for this class
            color = self.colors.get(class_name, [0, 255, 255])  # Default: yellow
            
            # Draw bounding box
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, line_thickness)
            
            # Draw label
            if show_labels:
                label = f"{class_name}: {confidence:.2f}"
                
                # Calculate label size
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 2
                (label_width, label_height), baseline = cv2.getTextSize(
                    label, font, font_scale, thickness
                )
                
                # Draw label background
                cv2.rectangle(
                    annotated_image,
                    (x1, y1 - label_height - baseline - 5),
                    (x1 + label_width, y1),
                    color,
                    -1
                )
                
                # Draw label text
                cv2.putText(
                    annotated_image,
                    label,
                    (x1, y1 - baseline - 2),
                    font,
                    font_scale,
                    (255, 255, 255),
                    thickness
                )
        
        return annotated_image
    
    
    def detect_on_document(self, 
                          document_path: str,
                          output_prefix: Optional[str] = None,
                          save_results: bool = True) -> Dict:
        """
        Detect objects on a document (image or PDF)
        
        Args:
            document_path: Path to document (image or PDF)
            output_prefix: Prefix for output filenames
            save_results: Whether to save annotated images
            
        Returns:
            Dictionary with detection results
        """
        self.logger.info("=" * 80)
        self.logger.info(f"Processing document: {document_path}")
        self.logger.info("=" * 80)
        
        if not os.path.exists(document_path):
            raise FileNotFoundError(f"Document not found: {document_path}")
        
        # Determine file type
        file_ext = Path(document_path).suffix.lower()
        
        # Load images
        if file_ext == '.pdf':
            self.logger.info("Converting PDF to images...")
            images = self.convert_pdf_to_image(document_path)
        elif file_ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
            images = [cv2.imread(document_path)]
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
        
        if not images:
            raise ValueError("No images loaded from document")
        
        self.logger.info(f"Loaded {len(images)} page(s)")
        
        # Process each page
        all_results = {
            'document_path': document_path,
            'num_pages': len(images),
            'pages': []
        }
        
        total_counts = {name: 0 for name in self.class_mapping.values()}
        
        for page_idx, image in enumerate(images):
            self.logger.info(f"\nProcessing page {page_idx + 1}/{len(images)}...")
            
            # Detect objects
            detections, detection_counts = self.detect_on_image(image)
            
            # Log detections
            self.logger.info(f"Found {len(detections)} object(s):")
            for class_name, count in detection_counts.items():
                if count > 0 and class_name != 'background':
                    self.logger.info(f"  - {class_name}: {count}")
                    total_counts[class_name] += count
            
            # Visualize detections
            if detections:
                annotated_image = self.visualize_detections(image, detections)
            else:
                annotated_image = image.copy()
            
            # Save results
            if save_results:
                # Generate output filename
                if output_prefix:
                    output_name = f"{output_prefix}_page{page_idx}.jpg"
                else:
                    doc_name = Path(document_path).stem
                    output_name = f"{doc_name}_page{page_idx}_detected.jpg"
                
                output_path = os.path.join(self.output_dir, output_name)
                cv2.imwrite(output_path, annotated_image)
                self.logger.info(f"✅ Saved to: {output_path}")
            
            # Store page results
            page_result = {
                'page_index': page_idx,
                'num_detections': len(detections),
                'detection_counts': detection_counts,
                'detections': detections
            }
            all_results['pages'].append(page_result)
        
        # Summary
        self.logger.info("\n" + "=" * 80)
        self.logger.info("Detection Summary")
        self.logger.info("=" * 80)
        self.logger.info(f"Total pages: {len(images)}")
        self.logger.info(f"Total detections across all pages:")
        for class_name, count in total_counts.items():
            if count > 0 and class_name != 'background':
                self.logger.info(f"  - {class_name}: {count}")
        
        all_results['total_counts'] = total_counts
        
        return all_results
    
    
    def batch_detect(self, input_dir: str, file_pattern: str = "*.pdf") -> List[Dict]:
        """
        Run detection on multiple documents
        
        Args:
            input_dir: Directory containing documents
            file_pattern: File pattern to match (e.g., "*.pdf", "*.jpg")
            
        Returns:
            List of detection results for each document
        """
        from glob import glob
        
        self.logger.info("=" * 80)
        self.logger.info(f"Batch processing documents in: {input_dir}")
        self.logger.info("=" * 80)
        
        # Find matching files
        search_pattern = os.path.join(input_dir, file_pattern)
        files = glob(search_pattern)
        
        if not files:
            self.logger.warning(f"No files found matching: {search_pattern}")
            return []
        
        self.logger.info(f"Found {len(files)} file(s)")
        
        # Process each file
        all_results = []
        
        for file_path in files:
            try:
                result = self.detect_on_document(file_path)
                all_results.append(result)
            except Exception as e:
                self.logger.error(f"Error processing {file_path}: {e}")
                continue
        
        self.logger.info("\n" + "=" * 80)
        self.logger.info("✅ Batch processing completed!")
        self.logger.info("=" * 80)
        
        return all_results


if __name__ == "__main__":
    import sys
    
    # Example usage
    if len(sys.argv) < 3:
        print("Usage: python inference.py <model_path> <document_path>")
        print("Example: python inference.py models/best.pt test_document.pdf")
        sys.exit(1)
    
    model_path = sys.argv[1]
    document_path = sys.argv[2]
    
    # Create detector
    detector = DocumentDetector(model_path)
    
    # Run detection
    results = detector.detect_on_document(document_path)


