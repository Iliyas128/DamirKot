"""
Data Preparation Module for Digital Inspector
Converts PDFs to images and creates YOLO dataset
"""

import os
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple
import random

import cv2
import numpy as np
from pdf2image import convert_from_path
from tqdm import tqdm

from utils import (
    setup_logging,
    load_config,
    load_json_annotations,
    create_directory_structure,
    bbox_to_yolo_format,
    get_class_id,
    validate_bbox,
    count_annotations_by_class,
    save_yolo_annotation,
    create_dataset_yaml,
    sanitize_filename
)


class DataPreparation:
    """
    Class for preparing YOLO dataset from PDFs and JSON annotations
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize DataPreparation
        
        Args:
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)
        self.logger = setup_logging()
        
        # Extract paths from config
        self.pdfs_dir = self.config['paths']['pdfs']
        self.selected_ann_path = self.config['paths']['selected_annotations']
        self.masked_ann_path = self.config['paths']['masked_annotations']
        self.yolo_dataset_path = self.config['paths']['yolo_dataset']
        
        # Dataset parameters
        self.pdf_dpi = self.config['dataset']['pdf_dpi']
        self.train_split = self.config['dataset']['train_split']
        self.random_seed = self.config['dataset']['random_seed']
        
        # Class mapping
        self.class_mapping = self.config['classes']
        
        # Set random seed
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        
        self.logger.info("DataPreparation initialized")
        self.logger.info(f"PDF DPI: {self.pdf_dpi}")
        self.logger.info(f"Train/Val split: {self.train_split}/{1-self.train_split}")
        self.logger.info(f"Class mapping: {self.class_mapping}")
    
    
    def convert_pdf_to_images(self, pdf_path: str, output_dir: str) -> List[Tuple[str, np.ndarray]]:
        """
        Convert PDF to images
        
        Args:
            pdf_path: Path to PDF file
            output_dir: Directory to save images
            
        Returns:
            List of tuples (image_name, image_array)
        """
        pdf_name = Path(pdf_path).stem
        sanitized_name = sanitize_filename(pdf_name)
        
        try:
            # Convert PDF to images
            images = convert_from_path(pdf_path, dpi=self.pdf_dpi)
            
            image_list = []
            for page_idx, image in enumerate(images):
                # Convert PIL to numpy array
                image_np = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                
                # Create filename
                image_name = f"{sanitized_name}_page{page_idx}.jpg"
                image_path = os.path.join(output_dir, image_name)
                
                # Save image
                cv2.imwrite(image_path, image_np)
                
                image_list.append((image_name, image_np))
            
            return image_list
            
        except Exception as e:
            self.logger.error(f"Error converting PDF {pdf_path}: {e}")
            return []
    
    
    def process_annotations(self, 
                           selected_annotations: Dict,
                           masked_annotations: Dict,
                           pdf_name: str,
                           page_idx: int) -> Tuple[List[Tuple[int, float, float, float, float]], Dict]:
        """
        Process annotations for a specific page
        
        Args:
            selected_annotations: Selected annotations (classes 0, 1, 2)
            masked_annotations: Masked annotations (class 3)
            pdf_name: Name of PDF file
            page_idx: Page index
            
        Returns:
            Tuple of (yolo_annotations, page_size_dict)
        """
        yolo_annotations = []
        page_key = f"page_{page_idx}"
        
        # Get page size
        page_size = None
        
        # Process selected annotations (signature, stamp, qr_code)
        if pdf_name in selected_annotations:
            if page_key in selected_annotations[pdf_name]:
                page_data = selected_annotations[pdf_name][page_key]
                
                # Get page size
                if 'page_size' in page_data:
                    page_size = page_data['page_size']
                
                # Process annotations
                if 'annotations' in page_data:
                    for annotation_item in page_data['annotations']:
                        for ann_id, ann_data in annotation_item.items():
                            category = ann_data.get('category')
                            bbox = ann_data.get('bbox')
                            
                            if not category or not bbox:
                                continue
                            
                            # Validate bbox
                            if page_size and validate_bbox(bbox, page_size['width'], page_size['height'], self.logger):
                                # Get class ID
                                class_id = get_class_id(category, self.class_mapping)
                                
                                # Convert to YOLO format
                                x_center, y_center, norm_width, norm_height = bbox_to_yolo_format(
                                    bbox, page_size['width'], page_size['height']
                                )
                                
                                yolo_annotations.append((class_id, x_center, y_center, norm_width, norm_height))
        
        # Process masked annotations (background class)
        if pdf_name in masked_annotations:
            if page_key in masked_annotations[pdf_name]:
                page_data = masked_annotations[pdf_name][page_key]
                
                # Get page size if not already set
                if not page_size and 'page_size' in page_data:
                    page_size = page_data['page_size']
                
                # Process annotations
                if 'annotations' in page_data:
                    for annotation_item in page_data['annotations']:
                        for ann_id, ann_data in annotation_item.items():
                            bbox = ann_data.get('bbox')
                            
                            if not bbox:
                                continue
                            
                            # Validate bbox
                            if page_size and validate_bbox(bbox, page_size['width'], page_size['height'], self.logger):
                                # All masked annotations are class 3 (background)
                                class_id = 3
                                
                                # Convert to YOLO format
                                x_center, y_center, norm_width, norm_height = bbox_to_yolo_format(
                                    bbox, page_size['width'], page_size['height']
                                )
                                
                                yolo_annotations.append((class_id, x_center, y_center, norm_width, norm_height))
        
        return yolo_annotations, page_size
    
    
    def prepare_dataset(self) -> None:
        """
        Main method to prepare YOLO dataset
        """
        self.logger.info("=" * 80)
        self.logger.info("Starting dataset preparation")
        self.logger.info("=" * 80)
        
        # Load annotations
        self.logger.info("Loading annotations...")
        selected_annotations = load_json_annotations(self.selected_ann_path)
        masked_annotations = load_json_annotations(self.masked_ann_path)
        
        # Count annotations
        self.logger.info("\n--- Selected Annotations Statistics ---")
        selected_counts = count_annotations_by_class(selected_annotations, self.class_mapping)
        for class_name, count in selected_counts.items():
            self.logger.info(f"  {class_name}: {count}")
        
        self.logger.info("\n--- Masked Annotations Statistics ---")
        masked_counts = count_annotations_by_class(masked_annotations, self.class_mapping)
        self.logger.info(f"  background: {masked_counts.get('background', 0)}")
        
        # Create directory structure
        self.logger.info(f"\nCreating dataset directory: {self.yolo_dataset_path}")
        create_directory_structure(self.yolo_dataset_path)
        
        # Get list of PDFs
        pdf_files = [f for f in os.listdir(self.pdfs_dir) if f.endswith('.pdf')]
        self.logger.info(f"Found {len(pdf_files)} PDF files")
        
        # Split PDFs into train/val
        random.shuffle(pdf_files)
        train_count = int(len(pdf_files) * self.train_split)
        train_pdfs = set(pdf_files[:train_count])
        val_pdfs = set(pdf_files[train_count:])
        
        self.logger.info(f"Train PDFs: {len(train_pdfs)}")
        self.logger.info(f"Val PDFs: {len(val_pdfs)}")
        
        # Process each PDF
        train_stats = {'images': 0, 'annotations': {name: 0 for name in self.class_mapping.values()}}
        val_stats = {'images': 0, 'annotations': {name: 0 for name in self.class_mapping.values()}}
        
        self.logger.info("\n" + "=" * 80)
        self.logger.info("Converting PDFs to images and creating annotations")
        self.logger.info("=" * 80)
        
        for pdf_file in tqdm(pdf_files, desc="Processing PDFs"):
            pdf_path = os.path.join(self.pdfs_dir, pdf_file)
            
            # Determine split
            is_train = pdf_file in train_pdfs
            split_name = "train" if is_train else "val"
            stats = train_stats if is_train else val_stats
            
            # Output directories
            images_dir = os.path.join(self.yolo_dataset_path, "images", split_name)
            labels_dir = os.path.join(self.yolo_dataset_path, "labels", split_name)
            
            # Convert PDF to images (temporary directory)
            temp_dir = os.path.join(self.yolo_dataset_path, "temp")
            os.makedirs(temp_dir, exist_ok=True)
            
            image_list = self.convert_pdf_to_images(pdf_path, temp_dir)
            
            if not image_list:
                self.logger.warning(f"No images generated from {pdf_file}")
                continue
            
            # Process each page
            pdf_name_clean = Path(pdf_file).name  # Keep original name for matching
            
            for page_idx, (image_name, image_np) in enumerate(image_list):
                # Process annotations
                yolo_annotations, page_size = self.process_annotations(
                    selected_annotations,
                    masked_annotations,
                    pdf_name_clean,
                    page_idx
                )
                
                # Skip if no annotations
                if not yolo_annotations:
                    self.logger.debug(f"No annotations for {pdf_file} page {page_idx}, skipping")
                    continue
                
                # Move image to appropriate split directory
                temp_image_path = os.path.join(temp_dir, image_name)
                final_image_path = os.path.join(images_dir, image_name)
                shutil.move(temp_image_path, final_image_path)
                
                # Save YOLO annotations
                label_name = Path(image_name).stem + ".txt"
                label_path = os.path.join(labels_dir, label_name)
                save_yolo_annotation(label_path, yolo_annotations)
                
                # Update statistics
                stats['images'] += 1
                for class_id, _, _, _, _ in yolo_annotations:
                    class_name = self.class_mapping.get(class_id, 'unknown')
                    stats['annotations'][class_name] = stats['annotations'].get(class_name, 0) + 1
            
            # Clean up temp directory
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
        
        # Create dataset.yaml
        dataset_yaml_path = os.path.join(self.yolo_dataset_path, "dataset.yaml")
        create_dataset_yaml(dataset_yaml_path, self.yolo_dataset_path, self.class_mapping)
        self.logger.info(f"\nCreated dataset.yaml at {dataset_yaml_path}")
        
        # Print final statistics
        self.logger.info("\n" + "=" * 80)
        self.logger.info("Dataset preparation completed!")
        self.logger.info("=" * 80)
        
        self.logger.info(f"\n--- Train Set Statistics ---")
        self.logger.info(f"  Images: {train_stats['images']}")
        for class_name, count in train_stats['annotations'].items():
            self.logger.info(f"  {class_name}: {count}")
        
        self.logger.info(f"\n--- Validation Set Statistics ---")
        self.logger.info(f"  Images: {val_stats['images']}")
        for class_name, count in val_stats['annotations'].items():
            self.logger.info(f"  {class_name}: {count}")
        
        self.logger.info("\n✅ Dataset ready for training!")


if __name__ == "__main__":
    # Run data preparation
    data_prep = DataPreparation()
    data_prep.prepare_dataset()


