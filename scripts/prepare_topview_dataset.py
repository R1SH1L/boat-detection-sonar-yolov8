"""
Top-View Boat Images Dataset Preparation
Prepares the normal boat images for training Phase 2
"""

import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import random
import xml.etree.ElementTree as ET
import cv2

def parse_xml_to_yolo(xml_path, img_width, img_height):
    """Convert PascalVOC XML to YOLO format"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    yolo_annotations = []
    
    for obj in root.findall('object'):
        class_name = obj.find('name').text
        if class_name != 'boat':
            continue
        
        bbox = obj.find('bndbox')
        xmin = float(bbox.find('xmin').text)
        ymin = float(bbox.find('ymin').text)
        xmax = float(bbox.find('xmax').text)
        ymax = float(bbox.find('ymax').text)
        
        # Convert to YOLO format (normalized center x, center y, width, height)
        x_center = ((xmin + xmax) / 2) / img_width
        y_center = ((ymin + ymax) / 2) / img_height
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height
        
        # Class 0 for boat
        yolo_annotations.append(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    return yolo_annotations

def prepare_topview_dataset(
    topview_images_folder="data/boat_images",
    topview_annotations_folder="data/boat_images_annotations",
    output_folder="dataset_topview",
    train_ratio=0.7,
    val_ratio=0.2,
    test_ratio=0.1,
    seed=42
):
    """
    Prepare top-view boat images dataset in YOLO format
    Converts XML annotations to YOLO format
    """
    random.seed(seed)
    
    topview_images_path = Path(topview_images_folder)
    topview_annotations_path = Path(topview_annotations_folder)
    output_path = Path(output_folder)
    
    if not topview_images_path.exists():
        print(f"ERROR: {topview_images_folder} does not exist!")
        return 0
    
    if not topview_annotations_path.exists():
        print(f"ERROR: {topview_annotations_folder} does not exist!")
        print("Run: python scripts/auto_annotate_topview.py first")
        return 0
    
    # Get all annotated images (those with XML files)
    xml_files = list(topview_annotations_path.glob('*.xml'))
    
    if len(xml_files) == 0:
        print("ERROR: No XML annotations found!")
        print("Run: python scripts/auto_annotate_topview.py first")
        return 0
    
    print(f"Found {len(xml_files)} annotated images")
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        (output_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_path / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Split dataset
    train_files, temp_files = train_test_split(xml_files, train_size=train_ratio, random_state=seed)
    val_files, test_files = train_test_split(temp_files, train_size=val_ratio/(val_ratio+test_ratio), random_state=seed)
    
    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }
    
    print(f"\nDataset splits:")
    print(f"Train: {len(train_files)} images")
    print(f"Val: {len(val_files)} images")
    print(f"Test: {len(test_files)} images")
    
    # Process each split
    for split_name, xml_list in splits.items():
        print(f"\nProcessing {split_name} split...")
        
        for xml_file in xml_list:
            # Find corresponding image
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']
            image_file = None
            for ext in image_extensions:
                potential_image = topview_images_path / f"{xml_file.stem}{ext}"
                if potential_image.exists():
                    image_file = potential_image
                    break
            
            if not image_file:
                print(f"WARNING: Image not found for {xml_file.name}")
                continue
            
            # Get image dimensions
            img = cv2.imread(str(image_file))
            if img is None:
                print(f"WARNING: Could not read {image_file.name}")
                continue
            height, width = img.shape[:2]
            
            # Convert XML to YOLO format
            yolo_annotations = parse_xml_to_yolo(xml_file, width, height)
            
            if not yolo_annotations:
                continue
            
            # Copy image
            shutil.copy2(image_file, output_path / split_name / 'images' / image_file.name)
            
            # Save YOLO label
            label_file = output_path / split_name / 'labels' / f"{image_file.stem}.txt"
            with open(label_file, 'w') as f:
                f.write('\n'.join(yolo_annotations))
    
    # Create dataset.yaml
    yaml_content = f"""# Top-View Boat Detection Dataset
path: {output_path.absolute()}
train: train/images
val: val/images
test: test/images

# Classes
names:
  0: boat

# Number of classes
nc: 1
"""
    
    with open(output_path / 'dataset.yaml', 'w') as f:
        f.write(yaml_content)
    
    print(f"\n✓ Top-view dataset prepared at: {output_folder}")
    print(f"✓ Configuration saved to: {output_path / 'dataset.yaml'}")
    
    return len(xml_files)

def merge_datasets(
    sonar_dataset_folder="dataset",
    topview_dataset_folder="dataset_topview",
    merged_output_folder="dataset_merged"
):
    """
    Merge sonar and top-view datasets for Phase 2 training
    """
    print("\n" + "="*60)
    print("Merging Sonar and Top-View Datasets")
    print("="*60)
    
    sonar_path = Path(sonar_dataset_folder)
    topview_path = Path(topview_dataset_folder)
    merged_path = Path(merged_output_folder)
    
    # Check if datasets exist
    if not sonar_path.exists():
        print(f"ERROR: Sonar dataset not found at {sonar_dataset_folder}")
        return
    
    if not topview_path.exists():
        print(f"WARNING: Top-view dataset not found at {topview_dataset_folder}")
        print("Will copy only sonar dataset...")
    
    # Create merged dataset structure
    for split in ['train', 'val', 'test']:
        (merged_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (merged_path / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Copy sonar dataset
    for split in ['train', 'val', 'test']:
        print(f"\nCopying sonar {split} split...")
        
        # Copy images
        sonar_images = list((sonar_path / split / 'images').glob('*'))
        for img in sonar_images:
            shutil.copy2(img, merged_path / split / 'images' / f"sonar_{img.name}")
        
        # Copy labels
        sonar_labels = list((sonar_path / split / 'labels').glob('*'))
        for label in sonar_labels:
            shutil.copy2(label, merged_path / split / 'labels' / f"sonar_{label.name}")
        
        print(f"  Copied {len(sonar_images)} sonar images")
    
    # Copy top-view dataset if exists
    if topview_path.exists():
        for split in ['train', 'val', 'test']:
            topview_split = topview_path / split
            if not topview_split.exists():
                continue
                
            print(f"\nCopying top-view {split} split...")
            
            # Copy images
            topview_images = list((topview_split / 'images').glob('*'))
            for img in topview_images:
                shutil.copy2(img, merged_path / split / 'images' / f"topview_{img.name}")
            
            # Copy labels
            topview_labels = list((topview_split / 'labels').glob('*'))
            for label in topview_labels:
                shutil.copy2(label, merged_path / split / 'labels' / f"topview_{label.name}")
            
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
    
    print(f"\n✓ Merged dataset created at: {merged_output_folder}")
    print(f"✓ Configuration saved to: {merged_path / 'dataset.yaml'}")

if __name__ == "__main__":
    print("="*60)
    print("Top-View Dataset Preparation")
    print("="*60)
    
    count = prepare_topview_dataset()
    
    if count > 0:
        print("\n" + "="*60)
        print("Merging with Sonar Dataset")
        print("="*60)
        merge_datasets()
        
        print("\n" + "="*60)
        print("Next Steps:")
        print("="*60)
        print("Run: python scripts/train_sonar_topview.py")
