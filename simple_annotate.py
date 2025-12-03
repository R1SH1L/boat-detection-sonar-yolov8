"""
Simple Manual Annotation Tool using OpenCV
Draw bounding boxes with mouse clicks - no PyQt5 issues!
"""

import cv2
import os
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.dom import minidom

class SimpleAnnotator:
    def __init__(self, image_dir, output_dir):
        self.image_dir = Path(image_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Get all images
        self.image_files = sorted(list(self.image_dir.glob('*.jpg')) + 
                                  list(self.image_dir.glob('*.png')))
        
        self.current_idx = 0
        self.drawing = False
        self.start_point = None
        self.end_point = None
        self.bbox = None
        self.image = None
        self.display_image = None
        
    def create_xml(self, image_path, width, height, bbox):
        """Create PascalVOC XML annotation"""
        annotation = ET.Element('annotation')
        
        folder = ET.SubElement(annotation, 'folder')
        folder.text = 'preprocessed'
        
        filename = ET.SubElement(annotation, 'filename')
        filename.text = os.path.basename(image_path)
        
        path_el = ET.SubElement(annotation, 'path')
        path_el.text = str(image_path)
        
        source = ET.SubElement(annotation, 'source')
        database = ET.SubElement(source, 'database')
        database.text = 'Unknown'
        
        size = ET.SubElement(annotation, 'size')
        width_el = ET.SubElement(size, 'width')
        width_el.text = str(width)
        height_el = ET.SubElement(size, 'height')
        height_el.text = str(height)
        depth = ET.SubElement(size, 'depth')
        depth.text = '3'
        
        segmented = ET.SubElement(annotation, 'segmented')
        segmented.text = '0'
        
        x1, y1, x2, y2 = bbox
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
        xmin.text = str(int(x1))
        ymin = ET.SubElement(bndbox, 'ymin')
        ymin.text = str(int(y1))
        xmax = ET.SubElement(bndbox, 'xmax')
        xmax.text = str(int(x2))
        ymax = ET.SubElement(bndbox, 'ymax')
        ymax.text = str(int(y2))
        
        xml_str = minidom.parseString(ET.tostring(annotation)).toprettyxml(indent="  ")
        return xml_str
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for drawing bounding box"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.end_point = (x, y)
            
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.end_point = (x, y)
                self.display_image = self.image.copy()
                cv2.rectangle(self.display_image, self.start_point, self.end_point, (0, 255, 0), 2)
                
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_point = (x, y)
            
            # Save bbox
            x1 = min(self.start_point[0], self.end_point[0])
            y1 = min(self.start_point[1], self.end_point[1])
            x2 = max(self.start_point[0], self.end_point[0])
            y2 = max(self.start_point[1], self.end_point[1])
            
            if x2 - x1 > 5 and y2 - y1 > 5:  # Minimum size
                self.bbox = (x1, y1, x2, y2)
                self.display_image = self.image.copy()
                cv2.rectangle(self.display_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    def annotate(self):
        """Main annotation loop"""
        if not self.image_files:
            print("❌ No images found in", self.image_dir)
            return
        
        print("="*60)
        print("Simple Annotation Tool")
        print("="*60)
        print("\nControls:")
        print("  - Click and drag to draw bounding box")
        print("  - Press 's' to SAVE annotation")
        print("  - Press 'n' to SKIP to next image (no save)")
        print("  - Press 'b' to go BACK to previous image")
        print("  - Press 'q' to QUIT")
        print("\nStarting annotation...")
        print("="*60)
        
        cv2.namedWindow('Annotator')
        cv2.setMouseCallback('Annotator', self.mouse_callback)
        
        while self.current_idx < len(self.image_files):
            image_file = self.image_files[self.current_idx]
            self.image = cv2.imread(str(image_file))
            
            if self.image is None:
                print(f"⚠️  Could not read: {image_file.name}")
                self.current_idx += 1
                continue
            
            self.display_image = self.image.copy()
            self.bbox = None
            
            # Check if already annotated
            xml_file = self.output_dir / f"{image_file.stem}.xml"
            already_annotated = "✓ ANNOTATED" if xml_file.exists() else ""
            
            while True:
                # Display info
                info_image = self.display_image.copy()
                text = f"Image {self.current_idx + 1}/{len(self.image_files)}: {image_file.name} {already_annotated}"
                cv2.putText(info_image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.7, (0, 255, 255), 2)
                cv2.putText(info_image, "Draw box | 's'=Save | 'n'=Skip | 'b'=Back | 'q'=Quit", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                cv2.imshow('Annotator', info_image)
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('s'):  # Save
                    if self.bbox:
                        h, w = self.image.shape[:2]
                        xml_content = self.create_xml(image_file, w, h, self.bbox)
                        
                        with open(xml_file, 'w') as f:
                            f.write(xml_content)
                        
                        print(f"✓ Saved: {xml_file.name}")
                        self.current_idx += 1
                        break
                    else:
                        print("⚠️  Draw a bounding box first!")
                
                elif key == ord('n'):  # Skip
                    print(f"⊘ Skipped: {image_file.name}")
                    self.current_idx += 1
                    break
                
                elif key == ord('b'):  # Back
                    if self.current_idx > 0:
                        self.current_idx -= 1
                        break
                
                elif key == ord('q'):  # Quit
                    print("\n✓ Annotation stopped")
                    cv2.destroyAllWindows()
                    return
        
        cv2.destroyAllWindows()
        print("\n" + "="*60)
        print("✅ Annotation Complete!")
        print(f"Annotated files saved to: {self.output_dir}")
        print("="*60)
        
        # Count annotations
        xml_count = len(list(self.output_dir.glob('*.xml')))
        print(f"\nTotal annotations: {xml_count}")
        print("\nNext step:")
        print("  python scripts/prepare_dataset.py")

if __name__ == '__main__':
    annotator = SimpleAnnotator(
        image_dir='preprocessed',
        output_dir='annotations_xml'
    )
    annotator.annotate()
