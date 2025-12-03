"""
Training Script for Phase 1: Sonar Dataset Only
Trains YOLOv8 model on preprocessed sonar frames
"""

import os
import torch
from ultralytics import YOLO
from pathlib import Path
import yaml
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

def setup_training_environment():
    """Setup directories and check environment"""
    # Create results directory
    results_dir = Path("results/phase1_sonar_only")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Check CUDA availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*60}")
    print(f"Training Device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    print(f"{'='*60}\n")
    
    return results_dir, device

def train_phase1(
    data_yaml="dataset/dataset.yaml",
    model_size="n",  # n, s, m, l, x
    epochs=100,
    batch_size=16,
    img_size=640,
    patience=20,
    pretrained=True,
    device='cuda'
):
    """
    Train YOLOv8 model on sonar dataset only
    
    Args:
        data_yaml: Path to dataset configuration
        model_size: YOLOv8 model size (n=nano, s=small, m=medium, l=large, x=xlarge)
        epochs: Number of training epochs
        batch_size: Training batch size
        img_size: Input image size
        patience: Early stopping patience
        pretrained: Use pretrained weights (transfer learning)
        device: Training device
    """
    
    print("\n" + "="*60)
    print("PHASE 1: Training on Sonar Dataset Only")
    print("="*60 + "\n")
    
    # Setup environment
    results_dir, device = setup_training_environment()
    
    # Check if dataset exists
    if not Path(data_yaml).exists():
        print(f"ERROR: Dataset configuration not found at {data_yaml}")
        print("Please run prepare_dataset.py first!")
        return None
    
    # Load and display dataset info
    with open(data_yaml, 'r') as f:
        dataset_info = yaml.safe_load(f)
    
    print("Dataset Configuration:")
    print(f"  Path: {dataset_info['path']}")
    print(f"  Classes: {dataset_info['names']}")
    print(f"  Number of classes: {dataset_info['nc']}")
    
    # Count images in each split
    dataset_path = Path(dataset_info['path'])
    for split in ['train', 'val', 'test']:
        split_path = dataset_path / split / 'images'
        if split_path.exists():
            n_images = len(list(split_path.glob('*')))
            print(f"  {split.capitalize()}: {n_images} images")
    
    print()
    
    # Initialize model
    model_name = f"yolov8{model_size}.pt"
    print(f"Initializing YOLOv8{model_size.upper()} model...")
    print(f"Pretrained weights: {pretrained}")
    print()
    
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
        'name': 'phase1_sonar_only',
        'exist_ok': True,
        
        # Optimization
        'optimizer': 'AdamW',
        'lr0': 0.001,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        
        # Augmentation (already done, but YOLO adds more)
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
        'phase': 1,
        'description': 'Training on sonar dataset only',
        'model': model_name,
        'dataset': data_yaml,
        'training_params': training_params,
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
        model_save_path = results_dir / f"best_model_phase1.pt"
        model.save(model_save_path)
        print(f"✓ Best model saved to: {model_save_path}")
        
        # Training summary
        print("\nTraining Summary:")
        print(f"  Best epoch: {results.best_epoch}")
        print(f"  Best fitness: {results.best_fitness:.4f}")
        
        # Results are automatically saved in results/phase1_sonar_only/
        results_path = Path('results/phase1_sonar_only')
        print(f"\n✓ Training results saved to: {results_path}")
        print(f"✓ Plots and metrics available in the results folder")
        
        return model, results
        
    except Exception as e:
        print(f"\nERROR during training: {e}")
        import traceback
        traceback.print_exc()
        return None

def plot_training_metrics(results_dir="results/phase1_sonar_only"):
    """Plot training metrics from results.csv"""
    import pandas as pd
    
    results_path = Path(results_dir)
    csv_file = results_path / 'results.csv'
    
    if not csv_file.exists():
        print(f"Results file not found: {csv_file}")
        return
    
    # Read results
    df = pd.read_csv(csv_file)
    df.columns = df.columns.str.strip()
    
    # Create plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Phase 1: Training on Sonar Dataset Only', fontsize=16, fontweight='bold')
    
    # Loss plots
    if 'train/box_loss' in df.columns:
        axes[0, 0].plot(df['epoch'], df['train/box_loss'], label='Train Box Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Box Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    if 'train/cls_loss' in df.columns:
        axes[0, 1].plot(df['epoch'], df['train/cls_loss'], label='Train Class Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Classification Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    if 'train/dfl_loss' in df.columns:
        axes[0, 2].plot(df['epoch'], df['train/dfl_loss'], label='Train DFL Loss')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Loss')
        axes[0, 2].set_title('DFL Loss')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
    
    # Metrics plots
    if 'metrics/precision(B)' in df.columns:
        axes[1, 0].plot(df['epoch'], df['metrics/precision(B)'], label='Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].set_title('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    if 'metrics/recall(B)' in df.columns:
        axes[1, 1].plot(df['epoch'], df['metrics/recall(B)'], label='Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_title('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    if 'metrics/mAP50(B)' in df.columns and 'metrics/mAP50-95(B)' in df.columns:
        axes[1, 2].plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP@0.5')
        axes[1, 2].plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95')
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].set_ylabel('mAP')
        axes[1, 2].set_title('Mean Average Precision')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = results_path / 'training_metrics_custom.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Training metrics plot saved to: {plot_path}")
    
    plt.close()

def main():
    """Main training function"""
    
    # Training configuration
    config = {
        'data_yaml': 'dataset/dataset.yaml',
        'model_size': 'n',  # Start with nano model (fastest)
        'epochs': 100,
        'batch_size': 16,
        'img_size': 640,
        'patience': 20,
        'pretrained': True,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    print("\n" + "="*60)
    print("YOLOv8 Training - Phase 1: Sonar Dataset Only")
    print("="*60)
    
    # Train model
    result = train_phase1(**config)
    
    if result is not None:
        # Plot metrics
        plot_training_metrics()
        
        print("\n" + "="*60)
        print("Next Steps:")
        print("="*60)
        print("1. Review training results in: results/phase1_sonar_only/")
        print("2. Check metrics: precision, recall, mAP")
        print("3. Evaluate model: python scripts/evaluate_model.py --phase 1")
        print("4. If satisfied, proceed to Phase 2: python scripts/train_sonar_topview.py")
    else:
        print("\nTraining failed. Please check the errors above.")

if __name__ == "__main__":
    main()
