"""
Comparative Evaluation of Phase 1 vs Phase 2 Models
Analyzes performance differences and generates comparison visualizations
"""

import os
from pathlib import Path
from ultralytics import YOLO
import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def evaluate_model_on_test_set(model_path, test_data_yaml, output_folder, model_name):
    """Evaluate a single model on test set"""
    print(f"\n{'='*60}")
    print(f"Evaluating {model_name}")
    print(f"{'='*60}\n")
    
    # Create output directory
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load model
    model = YOLO(model_path)
    
    # Run validation on test set
    results = model.val(
        data=test_data_yaml,
        split='test',
        conf=0.25,
        iou=0.45,
        save_json=True,
        save_hybrid=False,
        plots=True,
        project=output_folder,
        name='',
        exist_ok=True
    )
    
    # Extract metrics
    metrics = {
        'model': model_name,
        'precision': float(results.box.p[0]) if hasattr(results.box, 'p') else float(results.box.all_ap.mean()),
        'recall': float(results.box.r[0]) if hasattr(results.box, 'r') else float(results.box.all_ap.mean()),
        'mAP50': float(results.box.map50),
        'mAP50_95': float(results.box.map),
        'f1_score': 2 * (float(results.box.p[0]) * float(results.box.r[0])) / (float(results.box.p[0]) + float(results.box.r[0])) if hasattr(results.box, 'p') and hasattr(results.box, 'r') else 0.0
    }
    
    # Save metrics
    with open(output_path / f'{model_name}_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✓ {model_name} Evaluation Complete!")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  mAP@0.5: {metrics['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95: {metrics['mAP50_95']:.4f}")
    print(f"  F1-Score: {metrics['f1_score']:.4f}")
    
    return metrics

def create_comparison_plots(phase1_metrics, phase2_metrics, output_folder):
    """Create comparison visualizations"""
    print(f"\n{'='*60}")
    print("Creating Comparison Plots")
    print(f"{'='*60}\n")
    
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Prepare data for plotting
    metrics_names = ['Precision', 'Recall', 'mAP@0.5', 'mAP@0.5:0.95', 'F1-Score']
    phase1_values = [
        phase1_metrics['precision'],
        phase1_metrics['recall'],
        phase1_metrics['mAP50'],
        phase1_metrics['mAP50_95'],
        phase1_metrics['f1_score']
    ]
    phase2_values = [
        phase2_metrics['precision'],
        phase2_metrics['recall'],
        phase2_metrics['mAP50'],
        phase2_metrics['mAP50_95'],
        phase2_metrics['f1_score']
    ]
    
    # 1. Bar Chart Comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(metrics_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, phase1_values, width, label='Phase 1 (Sonar Only)', color='#3498db')
    bars2 = ax.bar(x + width/2, phase2_values, width, label='Phase 2 (Sonar + Top-View)', color='#e74c3c')
    
    ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison: Phase 1 vs Phase 2', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, rotation=0)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1.05])
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path / 'comparison_bar_chart.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: comparison_bar_chart.png")
    plt.close()
    
    # 2. Radar Chart
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
    
    angles = np.linspace(0, 2 * np.pi, len(metrics_names), endpoint=False).tolist()
    phase1_values_plot = phase1_values + [phase1_values[0]]  # Close the plot
    phase2_values_plot = phase2_values + [phase2_values[0]]
    angles += angles[:1]
    
    ax.plot(angles, phase1_values_plot, 'o-', linewidth=2, label='Phase 1 (Sonar Only)', color='#3498db')
    ax.fill(angles, phase1_values_plot, alpha=0.25, color='#3498db')
    ax.plot(angles, phase2_values_plot, 'o-', linewidth=2, label='Phase 2 (Sonar + Top-View)', color='#e74c3c')
    ax.fill(angles, phase2_values_plot, alpha=0.25, color='#e74c3c')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics_names)
    ax.set_ylim(0, 1)
    ax.set_title('Performance Radar Chart', size=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_path / 'comparison_radar_chart.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: comparison_radar_chart.png")
    plt.close()
    
    # 3. Improvement Table
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('tight')
    ax.axis('off')
    
    improvements = []
    for i, metric in enumerate(metrics_names):
        diff = phase2_values[i] - phase1_values[i]
        pct = (diff / phase1_values[i] * 100) if phase1_values[i] > 0 else 0
        improvements.append([
            metric,
            f"{phase1_values[i]:.4f}",
            f"{phase2_values[i]:.4f}",
            f"{diff:+.4f}",
            f"{pct:+.2f}%"
        ])
    
    table = ax.table(
        cellText=improvements,
        colLabels=['Metric', 'Phase 1', 'Phase 2', 'Difference', 'Change (%)'],
        cellLoc='center',
        loc='center',
        colWidths=[0.25, 0.15, 0.15, 0.15, 0.15]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Color code improvements
    for i in range(1, len(improvements) + 1):
        diff = float(improvements[i-1][3])
        if diff > 0:
            table[(i, 3)].set_facecolor('#d4edda')  # Green for improvement
            table[(i, 4)].set_facecolor('#d4edda')
        elif diff < 0:
            table[(i, 3)].set_facecolor('#f8d7da')  # Red for degradation
            table[(i, 4)].set_facecolor('#f8d7da')
    
    plt.title('Performance Comparison Table', fontsize=14, fontweight='bold', pad=20)
    plt.savefig(output_path / 'comparison_table.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: comparison_table.png")
    plt.close()
    
    print(f"\n✓ All comparison plots saved to: {output_folder}/")

def generate_comparative_analysis(phase1_metrics, phase2_metrics, output_folder):
    """Generate textual comparative analysis"""
    output_path = Path(output_folder)
    
    analysis = []
    analysis.append("="*60)
    analysis.append("COMPARATIVE ANALYSIS: PHASE 1 vs PHASE 2")
    analysis.append("="*60)
    analysis.append("")
    
    # Model descriptions
    analysis.append("MODEL A (PHASE 1): Sonar Dataset Only")
    analysis.append("  - Training Data: 464 sonar frames")
    analysis.append("  - Architecture: YOLOv8n (3M parameters)")
    analysis.append("  - Training: From pretrained COCO weights")
    analysis.append("")
    
    analysis.append("MODEL B (PHASE 2): Sonar + Top-View Combined")
    analysis.append("  - Training Data: 471 images (464 sonar + 7 top-view)")
    analysis.append("  - Architecture: YOLOv8n (3M parameters)")
    analysis.append("  - Training: Fine-tuned from Phase 1 weights")
    analysis.append("")
    
    # Performance comparison
    analysis.append("-"*60)
    analysis.append("PERFORMANCE METRICS")
    analysis.append("-"*60)
    analysis.append("")
    analysis.append(f"{'Metric':<20} {'Phase 1':>12} {'Phase 2':>12} {'Difference':>12} {'Change':>10}")
    analysis.append("-"*68)
    
    metrics = [
        ('Precision', 'precision'),
        ('Recall', 'recall'),
        ('mAP@0.5', 'mAP50'),
        ('mAP@0.5:0.95', 'mAP50_95'),
        ('F1-Score', 'f1_score')
    ]
    
    for name, key in metrics:
        p1 = phase1_metrics[key]
        p2 = phase2_metrics[key]
        diff = p2 - p1
        pct = (diff / p1 * 100) if p1 > 0 else 0
        analysis.append(f"{name:<20} {p1:>12.4f} {p2:>12.4f} {diff:>+12.4f} {pct:>+9.2f}%")
    
    analysis.append("")
    analysis.append("-"*60)
    analysis.append("KEY FINDINGS")
    analysis.append("-"*60)
    analysis.append("")
    
    # Analyze improvements
    if phase2_metrics['mAP50'] > phase1_metrics['mAP50']:
        analysis.append(f"✓ Phase 2 shows IMPROVEMENT in mAP@0.5:")
        analysis.append(f"  {phase1_metrics['mAP50']:.4f} → {phase2_metrics['mAP50']:.4f} ({(phase2_metrics['mAP50']-phase1_metrics['mAP50'])*100:+.2f}%)")
    else:
        analysis.append(f"⚠ Phase 2 shows DECLINE in mAP@0.5:")
        analysis.append(f"  {phase1_metrics['mAP50']:.4f} → {phase2_metrics['mAP50']:.4f} ({(phase2_metrics['mAP50']-phase1_metrics['mAP50'])*100:+.2f}%)")
    
    analysis.append("")
    
    if phase2_metrics['precision'] > phase1_metrics['precision']:
        analysis.append(f"✓ Phase 2 has HIGHER precision (fewer false positives)")
    else:
        analysis.append(f"⚠ Phase 2 has LOWER precision (more false positives)")
    
    analysis.append("")
    
    if phase2_metrics['recall'] > phase1_metrics['recall']:
        analysis.append(f"✓ Phase 2 has HIGHER recall (detects more boats)")
    else:
        analysis.append(f"⚠ Phase 2 has LOWER recall (misses more boats)")
    
    analysis.append("")
    analysis.append("-"*60)
    analysis.append("FALSE POSITIVE ANALYSIS")
    analysis.append("-"*60)
    analysis.append("")
    
    # False positive discussion
    fp_phase1 = 1.0 - phase1_metrics['precision']
    fp_phase2 = 1.0 - phase2_metrics['precision']
    
    analysis.append(f"False Positive Rate:")
    analysis.append(f"  Phase 1: {fp_phase1*100:.2f}%")
    analysis.append(f"  Phase 2: {fp_phase2*100:.2f}%")
    analysis.append("")
    
    if fp_phase2 < fp_phase1:
        analysis.append("✓ Phase 2 has FEWER false positives")
        analysis.append("  Adding top-view images helped the model better distinguish boats")
    else:
        analysis.append("⚠ Phase 2 has MORE false positives")
        analysis.append("  Top-view images may have introduced confusion on sonar imagery")
    
    analysis.append("")
    analysis.append("Common False Positive Sources in Sonar:")
    analysis.append("  • Reflections from water surface")
    analysis.append("  • Underwater structures (rocks, debris)")
    analysis.append("  • Sonar artifacts and noise")
    analysis.append("  • Overlapping acoustic shadows")
    analysis.append("")
    
    analysis.append("-"*60)
    analysis.append("MITIGATION STRATEGIES")
    analysis.append("-"*60)
    analysis.append("")
    analysis.append("1. Data Augmentation:")
    analysis.append("   • More aggressive sonar-specific augmentations")
    analysis.append("   • Synthetic false positive examples for training")
    analysis.append("")
    analysis.append("2. Confidence Threshold Tuning:")
    analysis.append("   • Increase confidence threshold (0.25 → 0.40)")
    analysis.append("   • Trade-off: Higher precision, lower recall")
    analysis.append("")
    analysis.append("3. Post-Processing:")
    analysis.append("   • Temporal consistency checking across frames")
    analysis.append("   • Size/shape filtering (boats have typical dimensions)")
    analysis.append("   • Motion tracking (boats move, artifacts don't)")
    analysis.append("")
    analysis.append("4. Model Architecture:")
    analysis.append("   • Attention mechanisms for sonar-specific features")
    analysis.append("   • Separate detection heads for sonar vs top-view")
    analysis.append("")
    
    analysis.append("-"*60)
    analysis.append("RECOMMENDATIONS")
    analysis.append("-"*60)
    analysis.append("")
    
    if phase2_metrics['mAP50'] > phase1_metrics['mAP50']:
        analysis.append("✓ RECOMMENDATION: Use Phase 2 Model")
        analysis.append("  Phase 2 shows better overall performance with combined training")
    else:
        analysis.append("⚠ RECOMMENDATION: Use Phase 1 Model")
        analysis.append("  Phase 1 performs better on sonar-only data")
        analysis.append("  Top-view images did not improve sonar detection")
    
    analysis.append("")
    analysis.append("="*60)
    
    # Save analysis
    analysis_text = '\n'.join(analysis)
    with open(output_path / 'comparative_analysis.txt', 'w', encoding='utf-8') as f:
        f.write(analysis_text)
    
    print(analysis_text)
    print(f"\n✓ Comparative analysis saved to: {output_folder}/comparative_analysis.txt")
    
    return analysis_text

def main():
    print("="*60)
    print("Comparative Model Evaluation")
    print("="*60)
    
    # Paths
    phase1_model = "results/phase1_sonar_only/best_model_phase1.pt"
    phase2_model = "results/phase2_sonar_topview/best_model_phase2.pt"
    
    # Use original sonar test set for fair comparison
    test_data_yaml = "dataset/dataset.yaml"
    
    output_folder = "results/comparative_evaluation"
    
    # Check if models exist
    if not Path(phase1_model).exists():
        print(f"ERROR: Phase 1 model not found at {phase1_model}")
        return
    
    if not Path(phase2_model).exists():
        print(f"ERROR: Phase 2 model not found at {phase2_model}")
        return
    
    # Evaluate both models
    phase1_metrics = evaluate_model_on_test_set(
        phase1_model,
        test_data_yaml,
        f"{output_folder}/phase1",
        "Phase1_Sonar_Only"
    )
    
    phase2_metrics = evaluate_model_on_test_set(
        phase2_model,
        test_data_yaml,
        f"{output_folder}/phase2",
        "Phase2_Sonar_TopView"
    )
    
    # Create comparison plots
    create_comparison_plots(phase1_metrics, phase2_metrics, output_folder)
    
    # Generate textual analysis
    generate_comparative_analysis(phase1_metrics, phase2_metrics, output_folder)
    
    print(f"\n{'='*60}")
    print("Comparative Evaluation Complete!")
    print(f"{'='*60}")
    print(f"\nResults saved to: {output_folder}/")
    print("\nNext steps:")
    print("1. Review comparison plots")
    print("2. Run Phase 2 inference: python scripts/inference_video.py --phase2")
    print("3. Generate technical report")

if __name__ == "__main__":
    main()
