"""
Auto-annotate top-view boat images using pretrained YOLO
This will work well since pretrained YOLO is trained on normal images (not sonar)
"""

import os
from pathlib import Path
from ultralytics import YOLO
import cv2
from tqdm import tqdm
import xml.etree.ElementTree as ET

def create_pascal_voc_xml(image_path, boxes, output_folder):
    """Create PascalVOC XML annotation file"""
    img = cv2.imread(str(image_path))
    height, width, depth = img.shape
    
    annotation = ET.Element('annotation')
    
    folder = ET.SubElement(annotation, 'folder')
    folder.text = 'boat_images'
    
    filename = ET.SubElement(annotation, 'filename')
    filename.text = image_path.name
    
    path = ET.SubElement(annotation, 'path')
    path.text = str(image_path)
    
    source = ET.SubElement(annotation, 'source')
    database = ET.SubElement(source, 'database')
    database.text = 'Unknown'
    
    size = ET.SubElement(annotation, 'size')
    width_elem = ET.SubElement(size, 'width')
    width_elem.text = str(width)
    height_elem = ET.SubElement(size, 'height')
    height_elem.text = str(height)
    depth_elem = ET.SubElement(size, 'depth')
    depth_elem.text = str(depth)
    
    segmented = ET.SubElement(annotation, 'segmented')
    segmented.text = '0'
    
    for box in boxes:
        obj = ET.SubElement(annotation, 'object')
        
        name = ET.SubElement(obj, 'name')
        name.text = 'boat'
        
        pose = ET.SubElement(obj, 'pose')
        pose.text = 'Unspecified'
        
        truncated = ET.SubElement(obj, 'truncated')
        truncated.text = '0'
        
        difficult = ET.SubElement(obj, 'difficult')
        difficult.text = '0'
        
        bndbox = ET.SubElement(obj, 'bndbox')
        
        xmin = ET.SubElement(bndbox, 'xmin')
        xmin.text = str(int(box['xmin']))
        ymin = ET.SubElement(bndbox, 'ymin')
        ymin.text = str(int(box['ymin']))
        xmax = ET.SubElement(bndbox, 'xmax')
        xmax.text = str(int(box['xmax']))
        ymax = ET.SubElement(bndbox, 'ymax')
        ymax.text = str(int(box['ymax']))
    
    # Save XML file
    tree = ET.ElementTree(annotation)
    output_path = Path(output_folder) / f"{image_path.stem}.xml"
    tree.write(output_path)

def auto_annotate_topview_images(
    images_folder="data/boat_images",
    output_folder="data/boat_images_annotations",
    confidence_threshold=0.25
):
    """
    Auto-annotate top-view boat images using pretrained YOLOv8
    This works well because pretrained YOLO is trained on normal images
    """
    print("="*60)
    print("Auto-Annotating Top-View Boat Images")
    print("="*60)
    
    images_path = Path(images_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(images_path.glob(f'*{ext}')))
        image_files.extend(list(images_path.glob(f'*{ext.upper()}')))
    
    if len(image_files) == 0:
        print(f"ERROR: No images found in {images_folder}")
        return
    
    print(f"\n📸 Found {len(image_files)} images")
    print(f"🔍 Detecting boats (confidence >= {confidence_threshold})...")
    
    # Load pretrained YOLO model
    # Class 8 in COCO dataset is 'boat'
    model = YOLO('yolov8n.pt')
    
    annotated_count = 0
    skipped_count = 0
    
    for image_path in tqdm(image_files, desc="Processing"):
        # Run detection
        results = model(str(image_path), verbose=False)[0]
        
        # Filter for boat class (class 8 in COCO)
        boxes = []
        for box in results.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            
            if class_id == 8 and confidence >= confidence_threshold:  # class 8 = boat
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                boxes.append({
                    'xmin': x1,
                    'ymin': y1,
                    'xmax': x2,
                    'ymax': y2,
                    'confidence': confidence
                })
        
        # Create annotation if boats detected
        if boxes:
            create_pascal_voc_xml(image_path, boxes, output_path)
            annotated_count += 1
        else:
            skipped_count += 1
    
    print(f"\n✅ Auto-annotation complete!")
    print(f"   Annotated: {annotated_count} images")
    print(f"   Skipped: {skipped_count} images (no boat detected)")
    print(f"   Output: {output_folder}/")
    
    if annotated_count == 0:
        print(f"\n⚠️  WARNING: No boats detected in any image!")
        print(f"   Try lowering confidence_threshold (current: {confidence_threshold})")
    else:
        print(f"\n✓ Ready for dataset preparation!")
        print(f"   Next: Run prepare_topview_dataset.py to convert to YOLO format")
    
    return annotated_count

if __name__ == "__main__":
    annotated = auto_annotate_topview_images()
    
    if annotated > 0:
        print("\n" + "="*60)
        print("Next Steps:")
        print("="*60)
        print("1. Review annotations: Check data/boat_images_annotations/")
        print("2. Run: python scripts/prepare_topview_dataset.py")
        print("3. Run: python scripts/train_sonar_topview.py")
