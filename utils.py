"""
Utility functions for Digital Inspector project
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any
import yaml


def setup_logging(log_file: str = "digital_inspector.log") -> logging.Logger:
    """
    Setup logging configuration
    
    Args:
        log_file: Path to log file
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger("DigitalInspector")
    logger.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_format)
    
    # File handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_format)
    
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger


def load_config(config_path: str = "config.yaml") -> Dict:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def load_json_annotations(json_path: str) -> Dict:
    """
    Load annotations from JSON file
    
    Args:
        json_path: Path to JSON file
        
    Returns:
        Annotations dictionary
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Annotation file not found: {json_path}")
    
    with open(json_path, 'r', encoding='utf-8') as f:
        annotations = json.load(f)
    
    return annotations


def create_directory_structure(base_path: str) -> None:
    """
    Create YOLO dataset directory structure
    
    Args:
        base_path: Base path for YOLO dataset
    """
    dirs = [
        os.path.join(base_path, "images", "train"),
        os.path.join(base_path, "images", "val"),
        os.path.join(base_path, "labels", "train"),
        os.path.join(base_path, "labels", "val")
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)


def bbox_to_yolo_format(bbox: Dict[str, float], 
                        image_width: int, 
                        image_height: int) -> Tuple[float, float, float, float]:
    """
    Convert bbox from [x, y, width, height] to YOLO format
    [x_center, y_center, width, height] (normalized 0-1)
    
    Args:
        bbox: Bounding box dictionary with keys x, y, width, height
        image_width: Width of image in pixels
        image_height: Height of image in pixels
        
    Returns:
        Tuple of (x_center, y_center, norm_width, norm_height)
    """
    x = bbox['x']
    y = bbox['y']
    width = bbox['width']
    height = bbox['height']
    
    # Convert to center coordinates
    x_center = (x + width / 2) / image_width
    y_center = (y + height / 2) / image_height
    
    # Normalize dimensions
    norm_width = width / image_width
    norm_height = height / image_height
    
    # Clamp values to [0, 1]
    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    norm_width = max(0, min(1, norm_width))
    norm_height = max(0, min(1, norm_height))
    
    return x_center, y_center, norm_width, norm_height


def get_class_id(category: str, class_mapping: Dict[int, str]) -> int:
    """
    Get class ID from category name
    
    Args:
        category: Category name (e.g., "signature", "stamp", "qr_code")
        class_mapping: Dictionary mapping class IDs to names
        
    Returns:
        Class ID or 3 (background) if not found
    """
    # Reverse mapping: name -> id
    reverse_mapping = {name: idx for idx, name in class_mapping.items()}
    
    # Check if category is in target classes
    if category in reverse_mapping:
        return reverse_mapping[category]
    
    # All other categories are background (class 3)
    return 3


def validate_bbox(bbox: Dict[str, float], 
                  image_width: int, 
                  image_height: int,
                  logger: logging.Logger = None) -> bool:
    """
    Validate bounding box coordinates
    
    Args:
        bbox: Bounding box dictionary
        image_width: Image width
        image_height: Image height
        logger: Logger instance
        
    Returns:
        True if valid, False otherwise
    """
    try:
        x = bbox['x']
        y = bbox['y']
        width = bbox['width']
        height = bbox['height']
        
        # Check if coordinates are valid
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            if logger:
                logger.warning(f"Invalid bbox dimensions: {bbox}")
            return False
        
        # Check if bbox is within image bounds
        if x + width > image_width or y + height > image_height:
            if logger:
                logger.warning(f"Bbox out of image bounds: {bbox}, image size: {image_width}x{image_height}")
            # Allow slightly out of bounds (clipping will handle this)
            # return False
        
        return True
        
    except KeyError as e:
        if logger:
            logger.error(f"Missing key in bbox: {e}")
        return False


def count_annotations_by_class(annotations: Dict, class_mapping: Dict[int, str]) -> Dict[str, int]:
    """
    Count annotations by class
    
    Args:
        annotations: Annotations dictionary
        class_mapping: Class ID to name mapping
        
    Returns:
        Dictionary with class counts
    """
    counts = {name: 0 for name in class_mapping.values()}
    
    for pdf_name, pages in annotations.items():
        for page_name, page_data in pages.items():
            if 'annotations' not in page_data:
                continue
                
            for annotation_item in page_data['annotations']:
                for ann_id, ann_data in annotation_item.items():
                    category = ann_data.get('category', 'unknown')
                    class_id = get_class_id(category, class_mapping)
                    class_name = class_mapping.get(class_id, 'unknown')
                    counts[class_name] = counts.get(class_name, 0) + 1
    
    return counts


def save_yolo_annotation(label_path: str, annotations: List[Tuple[int, float, float, float, float]]) -> None:
    """
    Save YOLO format annotations to file
    
    Args:
        label_path: Path to save label file
        annotations: List of tuples (class_id, x_center, y_center, width, height)
    """
    with open(label_path, 'w') as f:
        for class_id, x_center, y_center, width, height in annotations:
            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")


def create_dataset_yaml(output_path: str, 
                       dataset_path: str, 
                       class_mapping: Dict[int, str]) -> None:
    """
    Create dataset.yaml file for YOLO training
    
    Args:
        output_path: Path to save dataset.yaml
        dataset_path: Absolute path to dataset directory
        class_mapping: Dictionary mapping class IDs to names
    """
    dataset_yaml = {
        'path': str(Path(dataset_path).absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(class_mapping),
        'names': class_mapping
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(dataset_yaml, f, default_flow_style=False)


def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename to remove special characters
    
    Args:
        filename: Original filename
        
    Returns:
        Sanitized filename
    """
    # Remove or replace special characters
    import re
    # Replace spaces and special chars with underscores
    sanitized = re.sub(r'[^\w\-.]', '_', filename)
    return sanitized


