"""
Inference Script for Sonar Video
Runs trained models on sonar video and generates annotated output
"""

import cv2
import torch
from ultralytics import YOLO
from pathlib import Path
import numpy as np
from datetime import datetime
import json
from tqdm import tqdm

def preprocess_frame(frame):
    """
    Apply same preprocessing as training
    """
    # Convert to grayscale if needed
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.copy()
    
    # Denoise (bilateral filter)
    denoised = cv2.bilateralFilter(gray, 7, 75, 75)
    
    # Contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    
    # Light sharpening
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]], np.float32)
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    
    # Convert back to BGR for model
    processed = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    
    return processed

def run_inference_on_video(
    model_path,
    video_path,
    output_path,
    conf_threshold=0.25,
    iou_threshold=0.45,
    apply_preprocessing=True,
    show_fps=True,
    save_stats=True
):
    """
    Run inference on video and create annotated output
    
    Args:
        model_path: Path to trained model
        video_path: Path to input video
        output_path: Path to save output video
        conf_threshold: Confidence threshold for detections
        iou_threshold: IOU threshold for NMS
        apply_preprocessing: Apply preprocessing to frames
        show_fps: Display FPS on output video
        save_stats: Save detection statistics
    """
    
    print("\n" + "="*60)
    print(f"Running Inference")
    print("="*60)
    print(f"Model: {model_path}")
    print(f"Video: {video_path}")
    print(f"Output: {output_path}")
    print(f"Preprocessing: {apply_preprocessing}")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"IOU threshold: {iou_threshold}")
    print("="*60 + "\n")
    
    # Load model
    if not Path(model_path).exists():
        print(f"ERROR: Model not found at {model_path}")
        return False
    
    print(f"Loading model...")
    model = YOLO(model_path)
    
    # Check CUDA
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    # Open video
    if not Path(video_path).exists():
        print(f"ERROR: Video not found at {video_path}")
        return False
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Could not open video {video_path}")
        return False
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video properties:")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps}")
    print(f"  Total frames: {total_frames}")
    print(f"  Duration: {total_frames/fps:.2f} seconds\n")
    
    # Setup video writer
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    # Statistics
    stats = {
        'model': str(model_path),
        'video': str(video_path),
        'total_frames': total_frames,
        'frames_with_detections': 0,
        'total_detections': 0,
        'avg_confidence': 0.0,
        'inference_times': [],
        'timestamp': datetime.now().isoformat()
    }
    
    # Process video
    print("Processing video...")
    frame_count = 0
    total_confidence = 0.0
    
    with tqdm(total=total_frames, desc="Inference") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Preprocess frame
            if apply_preprocessing:
                processed_frame = preprocess_frame(frame)
            else:
                processed_frame = frame.copy()
            
            # Run inference
            start_time = cv2.getTickCount()
            results = model(processed_frame, conf=conf_threshold, iou=iou_threshold, verbose=False)
            end_time = cv2.getTickCount()
            
            inference_time = (end_time - start_time) / cv2.getTickFrequency() * 1000  # ms
            stats['inference_times'].append(inference_time)
            
            # Draw detections on original frame
            annotated_frame = frame.copy()
            
            # Get detections
            for result in results:
                boxes = result.boxes
                
                if len(boxes) > 0:
                    stats['frames_with_detections'] += 1
                
                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # Update stats
                    stats['total_detections'] += 1
                    total_confidence += confidence
                    
                    # Draw bounding box
                    cv2.rectangle(annotated_frame, 
                                (int(x1), int(y1)), 
                                (int(x2), int(y2)), 
                                (0, 255, 0), 2)
                    
                    # Draw label
                    label = f"Boat {confidence:.2f}"
                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    
                    cv2.rectangle(annotated_frame,
                                (int(x1), int(y1) - label_size[1] - 10),
                                (int(x1) + label_size[0], int(y1)),
                                (0, 255, 0), -1)
                    
                    cv2.putText(annotated_frame, label,
                              (int(x1), int(y1) - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            # Show FPS
            if show_fps:
                fps_text = f"FPS: {1000/inference_time:.1f} | Frame: {frame_count}/{total_frames}"
                cv2.putText(annotated_frame, fps_text,
                          (10, 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Write frame
            out.write(annotated_frame)
            
            frame_count += 1
            pbar.update(1)
    
    # Release resources
    cap.release()
    out.release()
    
    # Calculate final statistics
    if stats['total_detections'] > 0:
        stats['avg_confidence'] = total_confidence / stats['total_detections']
    
    stats['avg_inference_time_ms'] = np.mean(stats['inference_times'])
    stats['min_inference_time_ms'] = np.min(stats['inference_times'])
    stats['max_inference_time_ms'] = np.max(stats['inference_times'])
    stats['avg_fps'] = 1000 / stats['avg_inference_time_ms']
    
    # Don't save all inference times (too large)
    stats['inference_times'] = {
        'mean': stats['avg_inference_time_ms'],
        'min': stats['min_inference_time_ms'],
        'max': stats['max_inference_time_ms']
    }
    
    print("\n" + "="*60)
    print("Inference Complete!")
    print("="*60)
    print(f"Frames processed: {frame_count}")
    print(f"Frames with detections: {stats['frames_with_detections']} ({stats['frames_with_detections']/frame_count*100:.1f}%)")
    print(f"Total detections: {stats['total_detections']}")
    print(f"Average confidence: {stats['avg_confidence']:.3f}")
    print(f"Average inference time: {stats['avg_inference_time_ms']:.2f} ms")
    print(f"Average FPS: {stats['avg_fps']:.1f}")
    print("="*60 + "\n")
    
    print(f"✓ Output video saved to: {output_path}")
    
    # Save statistics
    if save_stats:
        stats_path = output_path.parent / f"{output_path.stem}_stats.json"
        # Convert numpy types to Python types for JSON serialization
        stats_json = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v 
                      for k, v in stats.items()}
        with open(stats_path, 'w') as f:
            json.dump(stats_json, f, indent=2)
        print(f"✓ Statistics saved to: {stats_path}")
    
    return True

def main():
    """Main inference function"""
    
    print("\n" + "="*60)
    print("Boat Detection - Video Inference")
    print("="*60)
    
    # Check which models exist
    phase1_model = Path("results/phase1_sonar_only/best_model_phase1.pt")
    phase2_model = Path("results/phase2_sonar_topview/best_model_phase2.pt")
    
    video_path = "data/Oculus_20230110_135213_exported.mp4"
    
    if not Path(video_path).exists():
        print(f"\nERROR: Video not found at {video_path}")
        return
    
    # Run inference with Phase 1 model
    if phase1_model.exists():
        print("\n" + "="*60)
        print("Running inference with Phase 1 model (Sonar Only)")
        print("="*60)
        
        run_inference_on_video(
            model_path=str(phase1_model),
            video_path=video_path,
            output_path="results/inference_phase1_output.mp4",
            conf_threshold=0.25,
            apply_preprocessing=True
        )
    else:
        print(f"\nWARNING: Phase 1 model not found at {phase1_model}")
        print("Train Phase 1 model first: python scripts/train_sonar_only.py")
    
    # Run inference with Phase 2 model
    if phase2_model.exists():
        print("\n" + "="*60)
        print("Running inference with Phase 2 model (Sonar + Top-View)")
        print("="*60)
        
        run_inference_on_video(
            model_path=str(phase2_model),
            video_path=video_path,
            output_path="results/inference_phase2_output.mp4",
            conf_threshold=0.25,
            apply_preprocessing=True
        )
    else:
        print(f"\nWARNING: Phase 2 model not found at {phase2_model}")
        print("Train Phase 2 model first: python scripts/train_sonar_topview.py")
    
    print("\n" + "="*60)
    print("All Inference Complete!")
    print("="*60)
    print("\nOutput videos:")
    print("  Phase 1: results/inference_phase1_output.mp4")
    print("  Phase 2: results/inference_phase2_output.mp4")
    print("\nCompare the videos to analyze:")
    print("  - Detection accuracy")
    print("  - False positive rates")
    print("  - Visual quality of detections")

if __name__ == "__main__":
    main()
