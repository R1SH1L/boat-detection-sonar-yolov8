"""
Dataset Preparation Script
Converts XML annotations to YOLO format and splits dataset into train/val/test sets
"""

import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from sklearn.model_selection import train_test_split
import random

def convert_xml_to_yolo(xml_file, img_width, img_height):
    """
    Convert Pascal VOC XML annotation to YOLO format
    Returns: list of normalized [class_id, x_center, y_center, width, height]
    """
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    yolo_annotations = []
    
    for obj in root.findall('object'):
        class_name = obj.find('name').text
        # Assuming 'boat' is class 0
        class_id = 0
        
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
        
        yolo_annotations.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    return yolo_annotations

def prepare_yolo_dataset(
    images_folder="preprocessed",
    annotations_folder="annotations_xml",
    output_folder="dataset",
    train_ratio=0.7,
    val_ratio=0.2,
    test_ratio=0.1,
    seed=42
):
    """
    Prepare YOLO format dataset with train/val/test splits
    """
    random.seed(seed)
    
    # Create output directory structure
    base_path = Path(output_folder)
    for split in ['train', 'val', 'test']:
        (base_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (base_path / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Get all preprocessed images
    images_path = Path(images_folder)
    annotations_path = Path(annotations_folder)
    
    image_files = sorted([f for f in images_path.glob('*.jpg')])
    
    print(f"Found {len(image_files)} images")
    
    # Filter images that have corresponding annotations
    annotated_images = []
    for img_file in image_files:
        xml_file = annotations_path / f"{img_file.stem}.xml"
        if xml_file.exists():
            annotated_images.append(img_file)
    
    print(f"Found {len(annotated_images)} annotated images")
    
    if len(annotated_images) == 0:
        print("ERROR: No annotated images found!")
        print("Please annotate frames in the 'preprocessed' folder using labelImg or similar tool")
        print("Save annotations as XML files in the 'annotations_xml' folder")
        return
    
    # Split dataset
    train_files, temp_files = train_test_split(
        annotated_images, 
        test_size=(1-train_ratio), 
        random_state=seed
    )
    
    val_size = val_ratio / (val_ratio + test_ratio)
    val_files, test_files = train_test_split(
        temp_files,
        test_size=(1-val_size),
        random_state=seed
    )
    
    print(f"\nDataset splits:")
    print(f"Train: {len(train_files)} images")
    print(f"Val: {len(val_files)} images")
    print(f"Test: {len(test_files)} images")
    
    # Process each split
    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }
    
    for split_name, files in splits.items():
        print(f"\nProcessing {split_name} split...")
        
        for img_file in files:
            # Copy image
            dest_img = base_path / split_name / 'images' / img_file.name
            shutil.copy2(img_file, dest_img)
            
            # Convert and save annotation
            xml_file = annotations_path / f"{img_file.stem}.xml"
            
            # Get image dimensions from XML or load image
            tree = ET.parse(xml_file)
            root = tree.getroot()
            size = root.find('size')
            img_width = int(size.find('width').text)
            img_height = int(size.find('height').text)
            
            # Convert to YOLO format
            yolo_annotations = convert_xml_to_yolo(xml_file, img_width, img_height)
            
            # Save YOLO annotation
            label_file = base_path / split_name / 'labels' / f"{img_file.stem}.txt"
            with open(label_file, 'w') as f:
                f.write('\n'.join(yolo_annotations))
    
    # Create dataset.yaml configuration file
    yaml_content = f"""# Boat Detection Dataset Configuration
path: {base_path.absolute()}  # dataset root dir
train: train/images  # train images (relative to 'path')
val: val/images  # val images (relative to 'path')
test: test/images  # test images (relative to 'path')

# Classes
names:
  0: boat

# Number of classes
nc: 1
"""
    
    with open(base_path / 'dataset.yaml', 'w') as f:
        f.write(yaml_content)
    
    print(f"\n✓ Dataset prepared successfully!")
    print(f"✓ Configuration saved to: {base_path / 'dataset.yaml'}")
    print(f"\nNext steps:")
    print("1. Review the dataset splits")
    print("2. Run data augmentation if needed")
    print("3. Start training with train_sonar_only.py")

if __name__ == "__main__":
    prepare_yolo_dataset()
