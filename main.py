"""
Main script for Digital Inspector project
Orchestrates data preparation, training, and inference
"""

import argparse
import os
import sys
from pathlib import Path

from data_preparation import DataPreparation
from model_trainer import ModelTrainer
from inference import DocumentDetector
from utils import setup_logging, load_config


def prepare_data(config_path: str = "config.yaml"):
    """
    Prepare YOLO dataset from PDFs and annotations
    
    Args:
        config_path: Path to configuration file
    """
    print("\n" + "=" * 80)
    print("STEP 1: DATA PREPARATION")
    print("=" * 80 + "\n")
    
    data_prep = DataPreparation(config_path)
    data_prep.prepare_dataset()


def train_model(config_path: str = "config.yaml", resume: bool = False):
    """
    Train YOLO model
    
    Args:
        config_path: Path to configuration file
        resume: Resume training from last checkpoint
        
    Returns:
        Path to best model
    """
    print("\n" + "=" * 80)
    print("STEP 2: MODEL TRAINING")
    print("=" * 80 + "\n")
    
    trainer = ModelTrainer(config_path)
    best_model = trainer.train(resume=resume)
    
    if best_model:
        print("\n" + "=" * 80)
        print("STEP 3: MODEL VALIDATION")
        print("=" * 80 + "\n")
        trainer.validate(best_model)
    
    return best_model


def run_inference(model_path: str, 
                 document_path: str = None,
                 batch_dir: str = None,
                 config_path: str = "config.yaml"):
    """
    Run inference on documents
    
    Args:
        model_path: Path to trained model
        document_path: Path to single document
        batch_dir: Directory for batch processing
        config_path: Path to configuration file
    """
    print("\n" + "=" * 80)
    print("INFERENCE MODE")
    print("=" * 80 + "\n")
    
    detector = DocumentDetector(model_path, config_path)
    
    if document_path:
        # Single document inference
        detector.detect_on_document(document_path)
    elif batch_dir:
        # Batch inference
        detector.batch_detect(batch_dir)
    else:
        print("Error: Either --document or --batch-dir must be specified for inference")
        sys.exit(1)


def full_pipeline(config_path: str = "config.yaml"):
    """
    Run full pipeline: data preparation + training + validation
    
    Args:
        config_path: Path to configuration file
    """
    logger = setup_logging()
    
    logger.info("=" * 80)
    logger.info("DIGITAL INSPECTOR - FULL PIPELINE")
    logger.info("=" * 80)
    
    # Step 1: Prepare data
    prepare_data(config_path)
    
    # Step 2: Train model
    best_model = train_model(config_path)
    
    if not best_model:
        logger.error("Training failed! Cannot proceed.")
        sys.exit(1)
    
    logger.info("\n" + "=" * 80)
    logger.info("✅ FULL PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("=" * 80)
    logger.info(f"\nBest model saved at: {best_model}")
    logger.info(f"\nTo run inference on a document:")
    logger.info(f"  python main.py --mode inference --model {best_model} --document <path/to/document.pdf>")


def main():
    """
    Main entry point
    """
    parser = argparse.ArgumentParser(
        description="Digital Inspector - Object Detection on Construction Documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline (data preparation + training)
  python main.py --mode full
  
  # Only prepare data
  python main.py --mode prepare
  
  # Only train model (assumes data is already prepared)
  python main.py --mode train
  
  # Resume training from checkpoint
  python main.py --mode train --resume
  
  # Run inference on a single document
  python main.py --mode inference --model models/best.pt --document test.pdf
  
  # Run batch inference on directory
  python main.py --mode inference --model models/best.pt --batch-dir test_docs/
  
  # Use custom config file
  python main.py --mode full --config custom_config.yaml
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['full', 'prepare', 'train', 'inference'],
        required=True,
        help='Execution mode'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file (default: config.yaml)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        help='Path to trained model (required for inference mode)'
    )
    
    parser.add_argument(
        '--document',
        type=str,
        help='Path to document for inference (PDF or image)'
    )
    
    parser.add_argument(
        '--batch-dir',
        type=str,
        help='Directory for batch inference'
    )
    
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume training from last checkpoint'
    )
    
    args = parser.parse_args()
    
    # Validate config file exists
    if not os.path.exists(args.config):
        print(f"Error: Config file not found: {args.config}")
        sys.exit(1)
    
    try:
        if args.mode == 'full':
            full_pipeline(args.config)
        
        elif args.mode == 'prepare':
            prepare_data(args.config)
        
        elif args.mode == 'train':
            train_model(args.config, resume=args.resume)
        
        elif args.mode == 'inference':
            if not args.model:
                print("Error: --model is required for inference mode")
                sys.exit(1)
            
            if not os.path.exists(args.model):
                print(f"Error: Model not found: {args.model}")
                sys.exit(1)
            
            run_inference(args.model, args.document, args.batch_dir, args.config)
        
    except KeyboardInterrupt:
        print("\n\n❌ Process interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()


