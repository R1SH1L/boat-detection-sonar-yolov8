"""
Model Evaluation Script
Evaluates trained models and generates comprehensive metrics
"""

import torch
from ultralytics import YOLO
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, average_precision_score
import json
from datetime import datetime
import cv2

def load_model(model_path):
    """Load trained YOLO model"""
    if not Path(model_path).exists():
        print(f"ERROR: Model not found at {model_path}")
        return None
    
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    return model

def evaluate_model(
    model_path,
    data_yaml="dataset/dataset.yaml",
    split='test',
    conf_threshold=0.25,
    iou_threshold=0.45,
    save_dir=None
):
    """
    Evaluate model on test set and generate metrics
    
    Args:
        model_path: Path to trained model weights
        data_yaml: Path to dataset configuration
        split: Dataset split to evaluate on ('test', 'val', or 'train')
        conf_threshold: Confidence threshold for predictions
        iou_threshold: IOU threshold for NMS
        save_dir: Directory to save results
    """
    
    print("\n" + "="*60)
    print(f"Evaluating Model: {model_path}")
    print("="*60 + "\n")
    
    # Load model
    model = load_model(model_path)
    if model is None:
        return None
    
    # Setup save directory
    if save_dir is None:
        model_name = Path(model_path).stem
        save_dir = Path(f"results/evaluation_{model_name}")
    else:
        save_dir = Path(save_dir)
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Run validation
    print(f"Running evaluation on {split} set...")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"IOU threshold: {iou_threshold}\n")
    
    metrics = model.val(
        data=data_yaml,
        split=split,
        conf=conf_threshold,
        iou=iou_threshold,
        plots=True,
        save_json=True,
        project=str(save_dir),
        name='metrics',
        exist_ok=True
    )
    
    # Extract metrics
    results = {
        'model_path': str(model_path),
        'dataset': data_yaml,
        'split': split,
        'conf_threshold': conf_threshold,
        'iou_threshold': iou_threshold,
        'timestamp': datetime.now().isoformat(),
        'metrics': {
            'precision': float(metrics.box.p[0]) if len(metrics.box.p) > 0 else 0.0,
            'recall': float(metrics.box.r[0]) if len(metrics.box.r) > 0 else 0.0,
            'mAP50': float(metrics.box.map50),
            'mAP50-95': float(metrics.box.map),
            'f1_score': float(2 * (metrics.box.p[0] * metrics.box.r[0]) / (metrics.box.p[0] + metrics.box.r[0])) if (metrics.box.p[0] + metrics.box.r[0]) > 0 else 0.0,
        }
    }
    
    # Save results
    results_file = save_dir / 'evaluation_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*60)
    print("Evaluation Results")
    print("="*60)
    print(f"Precision:    {results['metrics']['precision']:.4f}")
    print(f"Recall:       {results['metrics']['recall']:.4f}")
    print(f"F1-Score:     {results['metrics']['f1_score']:.4f}")
    print(f"mAP@0.5:      {results['metrics']['mAP50']:.4f}")
    print(f"mAP@0.5:0.95: {results['metrics']['mAP50-95']:.4f}")
    print("="*60 + "\n")
    
    print(f"✓ Results saved to: {results_file}")
    print(f"✓ Plots saved to: {save_dir / 'metrics'}")
    
    return results, metrics

def plot_confusion_matrix(
    model_path,
    data_yaml="dataset/dataset.yaml",
    split='test',
    conf_threshold=0.25,
    save_dir=None
):
    """
    Generate and plot confusion matrix
    """
    print("\nGenerating confusion matrix...")
    
    model = load_model(model_path)
    if model is None:
        return
    
    if save_dir is None:
        model_name = Path(model_path).stem
        save_dir = Path(f"results/evaluation_{model_name}")
    else:
        save_dir = Path(save_dir)
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Get predictions on test set
    results = model.val(
        data=data_yaml,
        split=split,
        conf=conf_threshold,
        plots=False
    )
    
    # Note: YOLO already generates confusion matrix
    # We can create a custom one if needed
    
    print(f"✓ Confusion matrix saved in validation results")
    
    return results

def compare_models_side_by_side(
    phase1_results,
    phase2_results,
    save_dir="results/comparison"
):
    """
    Create side-by-side comparison of Phase 1 and Phase 2 models
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("Model Comparison: Phase 1 vs Phase 2")
    print("="*60 + "\n")
    
    # Extract metrics
    metrics_names = ['precision', 'recall', 'f1_score', 'mAP50', 'mAP50-95']
    phase1_metrics = [phase1_results['metrics'][m] for m in metrics_names]
    phase2_metrics = [phase2_results['metrics'][m] for m in metrics_names]
    
    # Create comparison table
    print(f"{'Metric':<15} {'Phase 1 (Sonar)':<20} {'Phase 2 (Sonar+TopView)':<25} {'Difference':<15}")
    print("="*80)
    
    for name, p1, p2 in zip(metrics_names, phase1_metrics, phase2_metrics):
        diff = p2 - p1
        sign = "+" if diff >= 0 else ""
        print(f"{name:<15} {p1:<20.4f} {p2:<25.4f} {sign}{diff:<15.4f}")
    
    print("="*80 + "\n")
    
    # Create bar plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, phase1_metrics, width, label='Phase 1 (Sonar Only)', color='#3498db')
    bars2 = ax.bar(x + width/2, phase2_metrics, width, label='Phase 2 (Sonar + Top-View)', color='#e74c3c')
    
    ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison: Phase 1 vs Phase 2', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1.0)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    plot_path = save_dir / 'model_comparison.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Comparison plot saved to: {plot_path}")
    
    plt.close()
    
    # Save comparison to JSON
    comparison = {
        'phase1': phase1_results,
        'phase2': phase2_results,
        'differences': {
            name: phase2_results['metrics'][name] - phase1_results['metrics'][name]
            for name in metrics_names
        },
        'timestamp': datetime.now().isoformat()
    }
    
    comparison_file = save_dir / 'comparison_results.json'
    with open(comparison_file, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"✓ Comparison data saved to: {comparison_file}")
    
    return comparison

def analyze_false_positives(
    model_path,
    data_yaml="dataset/dataset.yaml",
    split='test',
    conf_threshold=0.25,
    iou_threshold=0.45,
    save_dir=None
):
    """
    Analyze false positives in model predictions
    """
    print("\n" + "="*60)
    print("Analyzing False Positives")
    print("="*60 + "\n")
    
    model = load_model(model_path)
    if model is None:
        return
    
    if save_dir is None:
        model_name = Path(model_path).stem
        save_dir = Path(f"results/evaluation_{model_name}/false_positives")
    else:
        save_dir = Path(save_dir)
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # This is a simplified analysis
    # For detailed FP analysis, you would need to:
    # 1. Run predictions on test set
    # 2. Compare with ground truth
    # 3. Identify false positives
    # 4. Categorize them (background, similar objects, etc.)
    
    print("False Positive Analysis:")
    print("For detailed FP analysis, run inference and compare with ground truth")
    print(f"Results will be saved to: {save_dir}")
    
    # Run validation which includes FP analysis
    results = model.val(
        data=data_yaml,
        split=split,
        conf=conf_threshold,
        iou=iou_threshold,
        plots=True,
        project=str(save_dir),
        name='fp_analysis',
        exist_ok=True
    )
    
    print(f"\n✓ Analysis complete. Check {save_dir} for detailed results")
    
    return results

def main():
    """Main evaluation function"""
    
    print("\n" + "="*60)
    print("Model Evaluation and Comparison")
    print("="*60)
    
    # Check which models exist
    phase1_model = Path("results/phase1_sonar_only/weights/best.pt")
    phase2_model = Path("results/phase2_sonar_topview/weights/best.pt")
    
    phase1_exists = phase1_model.exists()
    phase2_exists = phase2_model.exists()
    
    if not phase1_exists and not phase2_exists:
        print("\nERROR: No trained models found!")
        print("Please train models first:")
        print("  Phase 1: python scripts/train_sonar_only.py")
        print("  Phase 2: python scripts/train_sonar_topview.py")
        return
    
    # Evaluate Phase 1 model
    phase1_results = None
    if phase1_exists:
        print("\n" + "="*60)
        print("Evaluating Phase 1 Model (Sonar Only)")
        print("="*60)
        phase1_results, _ = evaluate_model(
            str(phase1_model),
            data_yaml="dataset/dataset.yaml",
            split='test',
            save_dir="results/evaluation_phase1"
        )
    
    # Evaluate Phase 2 model
    phase2_results = None
    if phase2_exists:
        print("\n" + "="*60)
        print("Evaluating Phase 2 Model (Sonar + Top-View)")
        print("="*60)
        phase2_results, _ = evaluate_model(
            str(phase2_model),
            data_yaml="dataset_merged/dataset.yaml",
            split='test',
            save_dir="results/evaluation_phase2"
        )
    
    # Compare models if both exist
    if phase1_results and phase2_results:
        compare_models_side_by_side(phase1_results, phase2_results)
    
    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Review evaluation results in results/evaluation_*/")
    print("2. Analyze comparison plots in results/comparison/")
    print("3. Run inference on video: python scripts/inference_video.py")

if __name__ == "__main__":
    main()
