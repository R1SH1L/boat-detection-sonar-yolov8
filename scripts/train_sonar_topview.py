"""
Training Script for Phase 2: Sonar + Top-View Dataset
Trains YOLOv8 model on combined sonar and top-view images
"""

import os
import torch
from ultralytics import YOLO
from pathlib import Path
import yaml
import json
from datetime import datetime
import matplotlib.pyplot as plt
import shutil

def setup_training_environment():
    """Setup directories and check environment"""
    results_dir = Path("results/phase2_sonar_topview")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*60}")
    print(f"Training Device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    print(f"{'='*60}\n")
    
    return results_dir, device

def merge_datasets_for_phase2():
    """
    Merge sonar and top-view datasets for Phase 2 training
    """
    print("\n" + "="*60)
    print("Merging Sonar and Top-View Datasets")
    print("="*60 + "\n")
    
    sonar_path = Path("dataset")
    topview_path = Path("dataset_topview")
    merged_path = Path("dataset_merged")
    
    # Check if datasets exist
    if not sonar_path.exists():
        print(f"ERROR: Sonar dataset not found at {sonar_path}")
        return False
    
    if not topview_path.exists():
        print(f"WARNING: Top-view dataset not found at {topview_path}")
        print("Will train on sonar dataset only...")
        print("To include top-view images:")
        print("1. Prepare top-view dataset using prepare_topview_dataset.py")
        print("2. Run this script again")
        return False
    
    # Create merged dataset structure
    for split in ['train', 'val', 'test']:
        (merged_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (merged_path / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Copy sonar dataset
    total_sonar = 0
    total_topview = 0
    
    for split in ['train', 'val', 'test']:
        print(f"Processing {split} split...")
        
        # Copy sonar images and labels
        sonar_images = list((sonar_path / split / 'images').glob('*'))
        for img in sonar_images:
            dest = merged_path / split / 'images' / f"sonar_{img.name}"
            if not dest.exists():
                shutil.copy2(img, dest)
        
        sonar_labels = list((sonar_path / split / 'labels').glob('*'))
        for label in sonar_labels:
            dest = merged_path / split / 'labels' / f"sonar_{label.name}"
            if not dest.exists():
                shutil.copy2(label, dest)
        
        total_sonar += len(sonar_images)
        print(f"  Copied {len(sonar_images)} sonar images")
        
        # Copy top-view images and labels
        topview_split = topview_path / split
        if topview_split.exists():
            topview_images = list((topview_split / 'images').glob('*'))
            for img in topview_images:
                dest = merged_path / split / 'images' / f"topview_{img.name}"
                if not dest.exists():
                    shutil.copy2(img, dest)
            
            topview_labels = list((topview_split / 'labels').glob('*'))
            for label in topview_labels:
                dest = merged_path / split / 'labels' / f"topview_{label.name}"
                if not dest.exists():
                    shutil.copy2(label, dest)
            
            total_topview += len(topview_images)
            print(f"  Copied {len(topview_images)} top-view images")
    
    # Create dataset.yaml
    yaml_content = f"""# Merged Boat Detection Dataset (Sonar + Top-View)
path: {merged_path.absolute()}
train: train/images
val: val/images
test: test/images

# Classes
names:
  0: boat

# Number of classes
nc: 1
"""
    
    with open(merged_path / 'dataset.yaml', 'w') as f:
        f.write(yaml_content)
    
    print(f"\n✓ Merged dataset created!")
    print(f"  Total sonar images: {total_sonar}")
    print(f"  Total top-view images: {total_topview}")
    print(f"  Total images: {total_sonar + total_topview}")
    print(f"✓ Configuration saved to: {merged_path / 'dataset.yaml'}\n")
    
    return True

def train_phase2(
    data_yaml="dataset_merged/dataset.yaml",
    model_size="n",
    epochs=100,
    batch_size=16,
    img_size=640,
    patience=20,
    pretrained=True,
    use_phase1_weights=True,
    device='cuda'
):
    """
    Train YOLOv8 model on combined sonar + top-view dataset
    
    Args:
        data_yaml: Path to merged dataset configuration
        model_size: YOLOv8 model size
        epochs: Number of training epochs
        batch_size: Training batch size
        img_size: Input image size
        patience: Early stopping patience
        pretrained: Use pretrained weights
        use_phase1_weights: Fine-tune from Phase 1 weights
        device: Training device
    """
    
    print("\n" + "="*60)
    print("PHASE 2: Training on Sonar + Top-View Dataset")
    print("="*60 + "\n")
    
    # Setup environment
    results_dir, device = setup_training_environment()
    
    # Merge datasets
    if not Path(data_yaml).exists():
        print("Merged dataset not found. Creating it now...")
        if not merge_datasets_for_phase2():
            print("\nERROR: Failed to create merged dataset")
            return None
    
    # Load dataset info
    with open(data_yaml, 'r') as f:
        dataset_info = yaml.safe_load(f)
    
    print("Dataset Configuration:")
    print(f"  Path: {dataset_info['path']}")
    print(f"  Classes: {dataset_info['names']}")
    
    # Count images
    dataset_path = Path(dataset_info['path'])
    for split in ['train', 'val', 'test']:
        split_path = dataset_path / split / 'images'
        if split_path.exists():
            images = list(split_path.glob('*'))
            n_sonar = len([i for i in images if 'sonar_' in i.name])
            n_topview = len([i for i in images if 'topview_' in i.name])
            print(f"  {split.capitalize()}: {len(images)} images ({n_sonar} sonar + {n_topview} top-view)")
    
    print()
    
    # Initialize model
    if use_phase1_weights:
        phase1_weights = Path("results/phase1_sonar_only/best_model_phase1.pt")
        if phase1_weights.exists():
            print(f"Loading Phase 1 weights from: {phase1_weights}")
            model = YOLO(str(phase1_weights))
            print("✓ Will fine-tune from Phase 1 model\n")
        else:
            print(f"WARNING: Phase 1 weights not found at {phase1_weights}")
            print("Using pretrained COCO weights instead\n")
            model_name = f"yolov8{model_size}.pt"
            model = YOLO(model_name)
    else:
        model_name = f"yolov8{model_size}.pt"
        print(f"Initializing YOLOv8{model_size.upper()} with pretrained COCO weights")
        model = YOLO(model_name)
    
    # Training parameters
    training_params = {
        'data': data_yaml,
        'epochs': epochs,
        'batch': batch_size,
        'imgsz': img_size,
        'patience': patience,
        'device': device,
        'project': 'results',
        'name': 'phase2_sonar_topview',
        'exist_ok': True,
        
        # Optimization
        'optimizer': 'AdamW',
        'lr0': 0.001,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        
        # Augmentation
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 10.0,
        'translate': 0.1,
        'scale': 0.2,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.1,
        
        # Validation
        'val': True,
        'save': True,
        'save_period': 10,
        'plots': True,
        'verbose': True,
    }
    
    print("Training Parameters:")
    for key, value in training_params.items():
        print(f"  {key}: {value}")
    print()
    
    # Save configuration
    config = {
        'phase': 2,
        'description': 'Training on sonar + top-view dataset',
        'dataset': data_yaml,
        'training_params': training_params,
        'use_phase1_weights': use_phase1_weights,
        'timestamp': datetime.now().isoformat(),
    }
    
    config_path = results_dir / 'training_config.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Configuration saved to: {config_path}\n")
    
    # Start training
    print("="*60)
    print("Starting Training...")
    print("="*60 + "\n")
    
    try:
        results = model.train(**training_params)
        
        print("\n" + "="*60)
        print("Training Complete!")
        print("="*60 + "\n")
        
        # Save final model
        model_save_path = results_dir / f"best_model_phase2.pt"
        model.save(model_save_path)
        print(f"✓ Best model saved to: {model_save_path}")
        
        # Training summary
        print("\nTraining Summary:")
        print(f"  Best epoch: {results.best_epoch}")
        print(f"  Best fitness: {results.best_fitness:.4f}")
        
        results_path = Path('results/phase2_sonar_topview')
        print(f"\n✓ Training results saved to: {results_path}")
        
        return model, results
        
    except Exception as e:
        print(f"\nERROR during training: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main training function"""
    
    config = {
        'data_yaml': 'dataset_merged/dataset.yaml',
        'model_size': 'n',
        'epochs': 100,
        'batch_size': 16,
        'img_size': 640,
        'patience': 20,
        'pretrained': True,
        'use_phase1_weights': True,  # Fine-tune from Phase 1
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    print("\n" + "="*60)
    print("YOLOv8 Training - Phase 2: Sonar + Top-View Dataset")
    print("="*60)
    
    # Train model
    result = train_phase2(**config)
    
    if result is not None:
        print("\n" + "="*60)
        print("Next Steps:")
        print("="*60)
        print("1. Review training results in: results/phase2_sonar_topview/")
        print("2. Compare with Phase 1 results")
        print("3. Evaluate both models: python scripts/compare_models.py")
        print("4. Run inference: python scripts/inference_video.py")
    else:
        print("\nTraining failed. Please check the errors above.")

if __name__ == "__main__":
    main()
