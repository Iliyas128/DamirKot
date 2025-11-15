"""
Model Training Module for Digital Inspector
Trains YOLOv8 model on prepared dataset
"""

import os
from pathlib import Path
from typing import Dict, Optional

from ultralytics import YOLO

from utils import setup_logging, load_config


class ModelTrainer:
    """
    Class for training YOLO model
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize ModelTrainer
        
        Args:
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)
        self.logger = setup_logging()
        
        # Extract paths from config
        self.yolo_dataset_path = self.config['paths']['yolo_dataset']
        self.models_output = self.config['paths']['models_output']
        
        # Training parameters
        self.model_name = self.config['training']['model']
        self.epochs = self.config['training']['epochs']
        self.imgsz = self.config['training']['imgsz']
        self.batch = self.config['training']['batch']
        self.patience = self.config['training']['patience']
        self.project_name = self.config['training']['project_name']
        
        # Augmentation parameters
        self.augmentation = self.config['training']['augmentation']
        
        # Create models output directory
        os.makedirs(self.models_output, exist_ok=True)
        
        self.logger.info("ModelTrainer initialized")
        self.logger.info(f"Model: {self.model_name}")
        self.logger.info(f"Epochs: {self.epochs}")
        self.logger.info(f"Image size: {self.imgsz}")
        self.logger.info(f"Batch size: {self.batch}")
    
    
    def train(self, resume: bool = False, weights: Optional[str] = None) -> str:
        """
        Train YOLO model
        
        Args:
            resume: Resume training from last checkpoint
            weights: Path to custom weights (optional)
            
        Returns:
            Path to best model weights
        """
        self.logger.info("=" * 80)
        self.logger.info("Starting model training")
        self.logger.info("=" * 80)
        
        # Dataset yaml path
        dataset_yaml = os.path.join(self.yolo_dataset_path, "dataset.yaml")
        
        if not os.path.exists(dataset_yaml):
            raise FileNotFoundError(f"Dataset YAML not found: {dataset_yaml}")
        
        self.logger.info(f"Dataset YAML: {dataset_yaml}")
        
        # Initialize model
        if weights:
            self.logger.info(f"Loading custom weights: {weights}")
            model = YOLO(weights)
        else:
            self.logger.info(f"Loading pretrained model: {self.model_name}")
            model = YOLO(self.model_name)
        
        # Train model
        self.logger.info("\n🚀 Starting training...\n")
        
        try:
            results = model.train(
                data=dataset_yaml,
                epochs=self.epochs,
                imgsz=self.imgsz,
                batch=self.batch,
                patience=self.patience,
                name=self.project_name,
                project=self.models_output,
                resume=resume,
                
                # Augmentations
                hsv_h=self.augmentation['hsv_h'],
                hsv_s=self.augmentation['hsv_s'],
                hsv_v=self.augmentation['hsv_v'],
                degrees=self.augmentation['degrees'],
                translate=self.augmentation['translate'],
                scale=self.augmentation['scale'],
                flipud=self.augmentation['flipud'],
                fliplr=self.augmentation['fliplr'],
                mosaic=self.augmentation['mosaic'],
                
                # Additional settings
                save=True,
                save_period=10,  # Save checkpoint every 10 epochs
                verbose=True,
                plots=True,
            )
            
            self.logger.info("\n" + "=" * 80)
            self.logger.info("Training completed!")
            self.logger.info("=" * 80)
            
            # Get best model path
            best_model_path = os.path.join(
                self.models_output, 
                self.project_name, 
                "weights", 
                "best.pt"
            )
            
            if os.path.exists(best_model_path):
                self.logger.info(f"\n✅ Best model saved at: {best_model_path}")
                
                # Copy to models directory for easy access
                final_model_path = os.path.join(self.models_output, "best.pt")
                import shutil
                shutil.copy(best_model_path, final_model_path)
                self.logger.info(f"✅ Model also copied to: {final_model_path}")
                
                return best_model_path
            else:
                self.logger.warning("Best model not found!")
                return None
                
        except Exception as e:
            self.logger.error(f"Error during training: {e}")
            raise
    
    
    def validate(self, model_path: str) -> Dict:
        """
        Validate trained model
        
        Args:
            model_path: Path to model weights
            
        Returns:
            Validation metrics
        """
        self.logger.info("=" * 80)
        self.logger.info("Validating model")
        self.logger.info("=" * 80)
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Load model
        model = YOLO(model_path)
        
        # Dataset yaml path
        dataset_yaml = os.path.join(self.yolo_dataset_path, "dataset.yaml")
        
        # Validate
        self.logger.info("Running validation...")
        metrics = model.val(data=dataset_yaml, split='val')
        
        # Print metrics
        self.logger.info("\n--- Validation Metrics ---")
        
        # Overall metrics
        if hasattr(metrics, 'box'):
            box_metrics = metrics.box
            self.logger.info(f"mAP@0.5: {box_metrics.map50:.4f}")
            self.logger.info(f"mAP@0.5:0.95: {box_metrics.map:.4f}")
            self.logger.info(f"Precision: {box_metrics.mp:.4f}")
            self.logger.info(f"Recall: {box_metrics.mr:.4f}")
            
            # Per-class metrics
            if hasattr(box_metrics, 'maps'):
                self.logger.info("\n--- Per-Class mAP@0.5 ---")
                class_mapping = self.config['classes']
                for class_id, class_name in class_mapping.items():
                    if class_id < len(box_metrics.maps):
                        map_val = box_metrics.maps[class_id]
                        # Only show metrics for classes 0, 1, 2 (ignore background)
                        if class_id in [0, 1, 2]:
                            self.logger.info(f"  {class_name}: {map_val:.4f}")
        
        self.logger.info("\n✅ Validation completed!")
        
        return metrics
    
    
    def export_model(self, model_path: str, format: str = "onnx") -> str:
        """
        Export model to different formats
        
        Args:
            model_path: Path to model weights
            format: Export format (onnx, torchscript, coreml, etc.)
            
        Returns:
            Path to exported model
        """
        self.logger.info(f"Exporting model to {format} format...")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Load model
        model = YOLO(model_path)
        
        # Export
        export_path = model.export(format=format)
        
        self.logger.info(f"✅ Model exported to: {export_path}")
        
        return export_path


if __name__ == "__main__":
    # Run training
    trainer = ModelTrainer()
    
    # Train model
    best_model = trainer.train()
    
    if best_model:
        # Validate model
        trainer.validate(best_model)
        
        # Optional: Export model to ONNX for deployment
        # trainer.export_model(best_model, format="onnx")


