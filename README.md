# Boat Detection in Sonar Imagery using YOLOv8

A deep learning-based object detection system for autonomous boat detection in sonar imagery, implementing and comparing two YOLOv8 models trained on different data combinations.

---

## 📋 Project Overview

This project develops and evaluates two boat detection models:
- **Model A (Phase 1)**: Trained exclusively on sonar frames
- **Model B (Phase 2)**: Trained on combined sonar and top-view optical boat images

**Key Results**:
- Model A: mAP@0.5 = 99.5%, mAP@0.5:0.95 = 79.2%
- Model B: mAP@0.5 = 99.5%, mAP@0.5:0.95 = 83.3% (+5.2% improvement)
- Both models: 100% Precision, 100% Recall on test set
- Real-time inference: ~52 FPS on RTX 3050 (4GB)

---

## 📁 Repository Structure

```
boat_detection/
├── data/                          # Raw data (gitignored)
│   ├── Oculus_20230110_135213_exported.mp4  # Sonar video
│   └── boat_images/               # Top-view optical images
├── annotations_xml/               # Manual annotations (PascalVOC XML) - kept in repo
├── scripts/                       # All processing and training scripts
│   ├── extract_frames.py          # Frame extraction from video
│   ├── preprocess_frames.py       # Image preprocessing pipeline
│   ├── prepare_dataset.py         # Dataset preparation & format conversion
│   ├── augment_dataset_opencv.py  # Data augmentation
│   ├── train_sonar_only.py        # Phase 1 training
│   ├── train_sonar_topview.py     # Phase 2 training
│   ├── evaluate_model.py          # Model evaluation
│   ├── comparative_evaluation.py  # Comparative analysis
│   ├── inference_video.py         # Video inference
│   └── auto_annotate_topview.py   # Auto-annotation for optical images
├── simple_annotate.py             # Custom annotation tool
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
└── README.md                      # This file

Generated folders (gitignored):
├── frames/                        # Extracted video frames
├── preprocessed/                  # Preprocessed frames
├── dataset/                       # Phase 1 dataset (YOLO format)
├── dataset_topview/               # Top-view dataset
├── dataset_merged/                # Phase 2 merged dataset
└── results/                       # Training outputs, models, evaluations
    ├── phase1_sonar_only/         # Phase 1 results & weights
    ├── phase2_sonar_topview/      # Phase 2 results & weights
    ├── evaluation_phase1/         # Phase 1 evaluation metrics
    ├── comparative_evaluation/    # Comparative analysis
    ├── inference_phase1_output.mp4
    └── inference_phase2_output.mp4
```

---

## 🛠️ Technologies & Libraries

### Core Framework
- **YOLOv8n** (Ultralytics) - Nano variant for efficient detection
- **PyTorch 2.7.1+cu118** - Deep learning framework with CUDA support
- **Python 3.12.10** - Programming language

### Computer Vision & Processing
- **OpenCV (cv2)** - Image preprocessing, augmentation, custom annotation tool
- **NumPy** - Numerical operations
- **Pillow (PIL)** - Image handling

### Machine Learning & Evaluation
- **Ultralytics** - YOLOv8 implementation and training utilities
- **Matplotlib** - Visualization and plotting
- **scikit-learn** - Train/test splitting

### Data Handling
- **lxml** - XML parsing for Pascal VOC annotations
- **tqdm** - Progress bars

### Development Environment
- **Windows 10/11** with PowerShell
- **NVIDIA GeForce RTX 3050 (4GB)** - GPU acceleration
- **CUDA 11.8** - GPU computing platform

---

## 🚀 Installation & Setup

### 1. Clone the Repository
```powershell
git clone <your-github-repo-url>
cd boat_detection
```

### 2. Create Virtual Environment
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

**Dependencies** (requirements.txt):
```
ultralytics>=8.0.0
opencv-python>=4.8.0
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
Pillow>=10.0.0
matplotlib>=3.7.0
lxml>=4.9.0
scikit-learn>=1.3.0
tqdm>=4.65.0
```

### 4. Verify Installation
```powershell
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
python -c "from ultralytics import YOLO; print('Ultralytics installed successfully')"
```

---

## 📊 Dataset Preparation

### Step 1: Frame Extraction
Extract frames from sonar video at 5 FPS:

```powershell
python scripts/extract_frames.py
```

**Output**: 571 frames saved to `frames/`

**Details**:
- Input: `data/Oculus_20230110_135213_exported.mp4` (114.17s, 1920×1080, 30 FPS)
- Extraction rate: 5 FPS (every 6th frame)
- Format: PNG

### Step 2: Preprocessing
Apply preprocessing pipeline to enhance sonar image quality:

```powershell
python scripts/preprocess_frames.py
```

**Preprocessing Pipeline**:
1. **Grayscale conversion** - Simplify to single channel
2. **Bilateral filter** (kernel=7, σ_color=75, σ_space=75) - Edge-preserving denoising
3. **CLAHE** (clipLimit=2.0, tileGridSize=(8,8)) - Adaptive histogram equalization
4. **Laplacian sharpening** (3×3 kernel) - Edge enhancement
5. **BGR conversion** - Convert back to 3-channel for YOLOv8

**Output**: 571 preprocessed frames saved to `preprocessed/`

### Step 3: Annotation

#### Manual Annotation Tool (Custom Solution)

After encountering issues with labelImg (PyQt5 conflicts) and poor results from semi-automatic blob detection (255 false positives), a custom OpenCV-based annotation tool was developed:

```powershell
python simple_annotate.py
```

**Tool Features**:
- Interactive mouse-based bounding box drawing
- Real-time visual feedback
- Frame navigation: `n` (next), `b` (back), `s` (save), `q` (quit)
- Output: Pascal VOC XML format
- Lightweight with no external GUI dependencies

**Challenges Overcome**:
1. ❌ **labelImg failure**: PyQt5 dependency conflicts on Windows
2. ❌ **Semi-auto blob detection**: Excessive false positives (sonar artifacts, noise)
3. ✅ **Custom tool solution**: Reliable, domain-specific, efficient

**Result**: 167 high-quality manual annotations saved to `annotations_xml/`

#### Auto-Annotation for Top-View Images

For optical boat images (where pretrained COCO models work well):

```powershell
python scripts/auto_annotate_topview.py
```

**Output**: 20 annotated top-view images saved to `data/boat_images_annotations/`

---

## 🏋️ Training

### Phase 1: Sonar Only Model

#### Prepare Dataset
Convert Pascal VOC XML to YOLO format and create train/val/test splits (70/20/10):

```powershell
python scripts/prepare_dataset.py
```

**Output**: 
- Dataset structure: `dataset/`
- Train: 116 images | Val: 33 images | Test: 18 images
- Format: YOLO (normalized cx, cy, w, h)

#### Augment Dataset
Apply 7 OpenCV-based augmentation techniques with 3× multiplier:

```powershell
python scripts/augment_dataset_opencv.py
```

**Augmentation Techniques**:
1. Horizontal flip (50% probability)
2. Brightness adjustment (±20%)
3. Contrast adjustment (±20%)
4. Gaussian noise (σ=10)
5. Rotation (±10 degrees)
6. Gaussian blur (kernel=3)
7. Combined transformations

**Output**: Train set expanded to 464 images (116 original + 348 augmented)

#### Train Model A
```powershell
python scripts/train_sonar_only.py
```

**Training Configuration**:
- **Architecture**: YOLOv8n (Nano)
- **Parameters**: 3.01M
- **Input size**: 640×640
- **Optimizer**: AdamW (lr=0.001, weight_decay=0.0005)
- **Batch size**: 16
- **Epochs**: 100 (early-stopped at epoch 16 with patience=20)
- **Augmentation**: Mosaic, mixup, HSV, flips (Ultralytics built-in)
- **Hardware**: NVIDIA RTX 3050 (4GB), CUDA 11.8

**Results**:
- Best epoch: 16
- Validation metrics: Precision 1.0, Recall 0.967, mAP@0.5 0.994, mAP@0.5:0.95 0.689
- Model saved: `results/phase1_sonar_only/weights/best.pt`

### Phase 2: Sonar + Top-View Model

#### Prepare Merged Dataset
```powershell
python scripts/prepare_topview_dataset.py
```

**Output**: 
- Top-view dataset: `dataset_topview/` (Train: 7, Val: 2, Test: 1)
- Merged dataset: `dataset_merged/` (Train: 471, Val: 35, Test: 19)

#### Train Model B
Fine-tune from Phase 1 best model:

```powershell
python scripts/train_sonar_topview.py
```

**Training Configuration**:
- **Base model**: Phase 1 best weights
- **Epochs**: 100 (completed full training)
- **Other params**: Same as Phase 1

**Results**:
- Completed 100 epochs
- Best validation metrics: Precision 0.993, Recall 0.943, mAP@0.5 0.972, mAP@0.5:0.95 0.661
- Model saved: `results/phase2_sonar_topview/weights/best.pt`

---

## 📈 Evaluation

### Phase 1 Evaluation
```powershell
python scripts/evaluate_model.py
```

**Test Set Results (18 images)**:
- Precision: 100.00%
- Recall: 100.00%
- mAP@0.5: 99.5%
- mAP@0.5:0.95: 79.2%

**Outputs**:
- JSON metrics: `results/evaluation_phase1/evaluation_results.json`
- Confusion matrix: `results/evaluation_phase1/confusion_matrix.png`
- PR curves: `results/evaluation_phase1/PR_curve.png`

### Comparative Evaluation
Compare both models on the same sonar test set:

```powershell
python scripts/comparative_evaluation.py
```

**Comparative Results**:

| Metric | Phase 1 (Sonar) | Phase 2 (Sonar + Top-View) | Improvement |
|--------|------------------:|----------------------------:|------------:|
| Precision | 100.00% | 100.00% | - |
| Recall | 100.00% | 100.00% | - |
| mAP@0.5 | 99.5% | 99.5% | - |
| mAP@0.5:0.95 | 79.2% | 83.3% | **+5.2%** |

**Outputs**:
- Analysis: `results/comparative_evaluation/comparative_analysis.txt`
- Comparison charts: `comparison_bar_chart.png`, `comparison_radar_chart.png`, `comparison_table.png`
- Per-model metrics: `results/comparative_evaluation/phase1/` and `phase2/`

---

## 🎥 Inference

### Run Video Inference
Process the full sonar video with both models:

```powershell
python scripts/inference_video.py
```

**Inference Statistics**:

**Model A (Phase 1)**:
- Frames processed: 3,425
- Frames with detections: 2,330 (68.0%)
- Total detections: 2,342
- Average confidence: 0.662
- FPS: 52.3

**Model B (Phase 2)**:
- Frames processed: 3,425
- Frames with detections: 2,609 (76.2%)
- Total detections: 2,730
- Average confidence: 0.778
- FPS: 52.4

**Outputs**:
- Videos: `results/inference_phase1_output.mp4`, `results/inference_phase2_output.mp4`
- Stats: `results/inference_phase1_output_stats.json`, `results/inference_phase2_output_stats.json`

---

## 🔍 Key Findings & Analysis

### Performance Comparison
1. **Strict mAP improvement**: Phase 2 shows +5.2% improvement in mAP@0.5:0.95 (stricter IoU thresholds)
2. **Perfect test metrics**: Both models achieve 100% precision and recall on held-out test set
3. **Inference improvement**: Phase 2 detects 8.2% more frames (76.2% vs 68.0%)
4. **Confidence boost**: Phase 2 shows 17.5% higher average confidence (0.778 vs 0.662)

### False Positive Analysis

**Common Sources**:
- Sonar artifacts and acoustic shadows
- Underwater reflections and multipath effects
- Bottom structures and debris
- Noise and speckle patterns

**Mitigation Strategies**:
1. **Temporal consistency**: Track detections across frames; reject isolated detections
2. **Size/shape filtering**: Filter detections outside expected boat dimensions
3. **Motion analysis**: Boats exhibit specific motion patterns in sonar
4. **Confidence threshold tuning**: Optimize threshold based on deployment requirements
5. **Ensemble methods**: Combine multiple model predictions

### Transfer Learning Effectiveness
- Adding top-view optical images (even small number) improves generalization
- Fine-tuning from Phase 1 leverages sonar-specific features while incorporating optical domain knowledge
- Demonstrates value of multi-domain training for robust detection

---

## 🚧 Challenges & Solutions

### 1. Annotation Tool Compatibility
**Challenge**: labelImg failed with PyQt5 dependency conflicts on Windows  
**Solution**: Developed custom OpenCV-based annotation tool (`simple_annotate.py`)  
**Impact**: 167 high-quality annotations created efficiently

### 2. Semi-Automatic Annotation Quality
**Challenge**: Blob detection produced 255 annotations with excessive false positives  
**Solution**: Manual annotation with custom tool proved more reliable  
**Impact**: Higher quality training data, better model performance

### 3. Domain-Specific Preprocessing
**Challenge**: Raw sonar images have low contrast and high noise  
**Solution**: Multi-stage preprocessing (bilateral + CLAHE + sharpening)  
**Impact**: Improved feature visibility for detection

### 4. Small Dataset Size
**Challenge**: Only 167 manually annotated frames  
**Solution**: Aggressive augmentation (7 techniques, 3× multiplier) + transfer learning  
**Impact**: Model achieved high performance despite limited data

### 5. GPU Memory Constraints
**Challenge**: RTX 3050 has only 4GB VRAM  
**Solution**: Used YOLOv8n (lightweight), batch size 16, 640×640 input  
**Impact**: Real-time inference (52 FPS) with good accuracy

---

## 📦 Deliverables

### Code & Scripts
✅ All training and evaluation scripts in `scripts/`  
✅ Custom annotation tool: `simple_annotate.py`  
✅ Complete data pipeline from extraction to inference

### Models & Weights
✅ Phase 1 model: `results/phase1_sonar_only/weights/best.pt` (6.2 MB)  
✅ Phase 2 model: `results/phase2_sonar_topview/weights/best.pt` (6.2 MB)  
✅ Training configs: JSON files in results folders

### Evaluation Metrics
✅ Confusion matrices for both models  
✅ mAP scores and precision-recall curves  
✅ Comparative analysis with charts  
✅ False positive analysis and mitigation strategies

### Inference Videos
✅ Model A output: `inference_phase1_output.mp4`  
✅ Model B output: `inference_phase2_output.mp4`  
✅ Statistics JSON files

### Documentation
✅ This comprehensive README  
✅ Annotations kept in repo: `annotations_xml/` (167 files)

---

## 🔄 Reproducibility

### Full Pipeline Execution
```powershell
# 1. Extract frames
python scripts/extract_frames.py

# 2. Preprocess
python scripts/preprocess_frames.py

# 3. Annotate (manual - use custom tool)
python simple_annotate.py

# 4. Prepare Phase 1 dataset
python scripts/prepare_dataset.py

# 5. Augment
python scripts/augment_dataset_opencv.py

# 6. Train Phase 1
python scripts/train_sonar_only.py

# 7. Evaluate Phase 1
python scripts/evaluate_model.py

# 8. Auto-annotate top-view images
python scripts/auto_annotate_topview.py

# 9. Prepare Phase 2 dataset
python scripts/prepare_topview_dataset.py

# 10. Train Phase 2
python scripts/train_sonar_topview.py

# 11. Comparative evaluation
python scripts/comparative_evaluation.py

# 12. Video inference
python scripts/inference_video.py
```

---

## 📝 Citation

If you use this code or methodology, please cite:

```
@misc{boat_detection_sonar_yolov8,
  title={Boat Detection in Sonar Imagery using YOLOv8},
  author={[Your Name]},
  year={2025},
  howpublished={\url{<your-github-repo-url>}}
}
```

---

## 📄 License

[Specify your license here - e.g., MIT, Apache 2.0, etc.]

---

## 👤 Author

**[Your Name]**  
Email: [your.email@example.com]  
GitHub: [your-github-username]

---

## 🙏 Acknowledgments

- Ultralytics for YOLOv8 implementation
- OpenCV community for computer vision tools
- PyTorch team for deep learning framework

---

## 📞 Contact

For questions, issues, or collaboration opportunities, please:
- Open an issue on GitHub
- Email: [your.email@example.com]

---

*Last updated: December 3, 2025*
