"""
Visualize annotations to verify dataset correctness
"""

import os
import json
import random
from pathlib import Path

import cv2
import numpy as np
from pdf2image import convert_from_path

from utils import load_config, load_json_annotations, setup_logging


def visualize_annotations_on_page(pdf_path: str,
                                  page_idx: int,
                                  selected_annotations: dict,
                                  masked_annotations: dict,
                                  pdf_name: str,
                                  output_path: str,
                                  dpi: int = 300):
    """
    Visualize annotations on a single PDF page
    
    Args:
        pdf_path: Path to PDF file
        page_idx: Page index
        selected_annotations: Selected annotations dict
        masked_annotations: Masked annotations dict
        pdf_name: PDF filename
        output_path: Path to save visualization
        dpi: DPI for PDF conversion
    """
    # Convert PDF page to image
    images = convert_from_path(pdf_path, dpi=dpi, first_page=page_idx+1, last_page=page_idx+1)
    if not images:
        print(f"Failed to convert page {page_idx} of {pdf_name}")
        return
    
    image = cv2.cvtColor(np.array(images[0]), cv2.COLOR_RGB2BGR)
    
    page_key = f"page_{page_idx}"
    
    # Colors for classes (BGR)
    colors = {
        'signature': (0, 255, 0),     # Green
        'stamp': (255, 0, 0),          # Blue
        'qr_code': (0, 0, 255),        # Red
        'background': (128, 128, 128)  # Gray
    }
    
    # Draw selected annotations (signature, stamp, qr_code)
    if pdf_name in selected_annotations:
        if page_key in selected_annotations[pdf_name]:
            page_data = selected_annotations[pdf_name][page_key]
            
            if 'annotations' in page_data:
                for annotation_item in page_data['annotations']:
                    for ann_id, ann_data in annotation_item.items():
                        category = ann_data.get('category')
                        bbox = ann_data.get('bbox')
                        
                        if not category or not bbox:
                            continue
                        
                        x = int(bbox['x'])
                        y = int(bbox['y'])
                        width = int(bbox['width'])
                        height = int(bbox['height'])
                        
                        color = colors.get(category, (0, 255, 255))
                        
                        # Draw rectangle
                        cv2.rectangle(image, (x, y), (x + width, y + height), color, 2)
                        
                        # Draw label
                        label = f"{category}"
                        cv2.putText(image, label, (x, y - 5),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Draw masked annotations (background)
    if pdf_name in masked_annotations:
        if page_key in masked_annotations[pdf_name]:
            page_data = masked_annotations[pdf_name][page_key]
            
            if 'annotations' in page_data:
                for annotation_item in page_data['annotations']:
                    for ann_id, ann_data in annotation_item.items():
                        bbox = ann_data.get('bbox')
                        
                        if not bbox:
                            continue
                        
                        x = int(bbox['x'])
                        y = int(bbox['y'])
                        width = int(bbox['width'])
                        height = int(bbox['height'])
                        
                        color = colors['background']
                        
                        # Draw rectangle (thinner for background)
                        cv2.rectangle(image, (x, y), (x + width, y + height), color, 1)
                        
                        # Draw label
                        label = "background"
                        cv2.putText(image, label, (x, y - 5),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    # Add legend
    legend_y = 30
    legend_items = [
        ('signature (class 0)', colors['signature']),
        ('stamp (class 1)', colors['stamp']),
        ('qr_code (class 2)', colors['qr_code']),
        ('background (class 3)', colors['background'])
    ]
    
    for label, color in legend_items:
        cv2.rectangle(image, (10, legend_y - 15), (30, legend_y - 5), color, -1)
        cv2.putText(image, label, (40, legend_y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.rectangle(image, (10, legend_y - 15), (30, legend_y - 5), (0, 0, 0), 1)
        legend_y += 25
    
    # Save image
    cv2.imwrite(output_path, image)
    print(f"✅ Saved: {output_path}")


def main():
    """
    Main function to visualize random samples from annotations
    """
    print("=" * 80)
    print("Annotation Visualization Tool")
    print("=" * 80)
    
    # Load config
    config = load_config()
    logger = setup_logging()
    
    # Load annotations
    logger.info("Loading annotations...")
    selected_annotations = load_json_annotations(config['paths']['selected_annotations'])
    masked_annotations = load_json_annotations(config['paths']['masked_annotations'])
    
    pdfs_dir = config['paths']['pdfs']
    
    # Create output directory
    output_dir = "annotation_visualizations"
    os.makedirs(output_dir, exist_ok=True)
    
    # Get list of PDFs with annotations
    pdf_files = set()
    for pdf_name in selected_annotations.keys():
        if os.path.exists(os.path.join(pdfs_dir, pdf_name)):
            pdf_files.add(pdf_name)
    
    logger.info(f"Found {len(pdf_files)} PDFs with annotations")
    
    # Randomly select a few PDFs to visualize
    num_samples = min(5, len(pdf_files))
    sample_pdfs = random.sample(list(pdf_files), num_samples)
    
    logger.info(f"\nVisualizing {num_samples} random samples...")
    
    for pdf_name in sample_pdfs:
        pdf_path = os.path.join(pdfs_dir, pdf_name)
        
        # Get available pages
        pages = []
        if pdf_name in selected_annotations:
            pages.extend(selected_annotations[pdf_name].keys())
        if pdf_name in masked_annotations:
            pages.extend(masked_annotations[pdf_name].keys())
        
        pages = list(set(pages))  # Remove duplicates
        
        if not pages:
            continue
        
        # Pick a random page
        page_key = random.choice(pages)
        page_idx = int(page_key.split('_')[1])
        
        # Create output filename
        output_name = f"{Path(pdf_name).stem}_page{page_idx}_annotated.jpg"
        output_path = os.path.join(output_dir, output_name)
        
        logger.info(f"\nProcessing: {pdf_name}, page {page_idx}")
        
        try:
            visualize_annotations_on_page(
                pdf_path,
                page_idx,
                selected_annotations,
                masked_annotations,
                pdf_name,
                output_path,
                dpi=300
            )
        except Exception as e:
            logger.error(f"Error processing {pdf_name}: {e}")
    
    print("\n" + "=" * 80)
    print(f"✅ Visualization complete! Check {output_dir}/ directory")
    print("=" * 80)
    print("\nLegend:")
    print("  🟢 Green = signature (class 0)")
    print("  🔵 Blue = stamp (class 1)")
    print("  🔴 Red = qr_code (class 2)")
    print("  ⚪ Gray = background (class 3)")


if __name__ == "__main__":
    main()


