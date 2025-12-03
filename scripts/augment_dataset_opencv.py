"""
Data Augmentation Script using only OpenCV (No torch/albumentations dependencies)
Applies various augmentations to increase dataset diversity for sonar imagery
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import random

def parse_yolo_label(label_file):
    """Parse YOLO format label file"""
    bboxes = []
    class_labels = []
    
    with open(label_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                class_id = int(parts[0])
                bbox = [float(x) for x in parts[1:5]]
                class_labels.append(class_id)
                bboxes.append(bbox)
    
    return bboxes, class_labels

def save_yolo_label(label_file, bboxes, class_labels):
    """Save YOLO format label file"""
    with open(label_file, 'w') as f:
        for bbox, cls in zip(bboxes, class_labels):
            f.write(f"{cls} {' '.join([f'{x:.6f}' for x in bbox])}\n")

def yolo_to_corners(bbox, img_w, img_h):
    """Convert YOLO bbox (x_center, y_center, width, height) to corners (x1, y1, x2, y2)"""
    x_center, y_center, width, height = bbox
    x1 = int((x_center - width / 2) * img_w)
    y1 = int((y_center - height / 2) * img_h)
    x2 = int((x_center + width / 2) * img_w)
    y2 = int((y_center + height / 2) * img_h)
    return x1, y1, x2, y2

def corners_to_yolo(x1, y1, x2, y2, img_w, img_h):
    """Convert corners to YOLO format"""
    x_center = ((x1 + x2) / 2) / img_w
    y_center = ((y1 + y2) / 2) / img_h
    width = (x2 - x1) / img_w
    height = (y2 - y1) / img_h
    return [x_center, y_center, width, height]

def horizontal_flip(image, bboxes):
    """Flip image and bboxes horizontally"""
    flipped_img = cv2.flip(image, 1)
    h, w = image.shape[:2]
    
    flipped_bboxes = []
    for bbox in bboxes:
        x1, y1, x2, y2 = yolo_to_corners(bbox, w, h)
        # Flip x coordinates
        new_x1 = w - x2
        new_x2 = w - x1
        flipped_bbox = corners_to_yolo(new_x1, y1, new_x2, y2, w, h)
        flipped_bboxes.append(flipped_bbox)
    
    return flipped_img, flipped_bboxes

def adjust_brightness_contrast(image, brightness=0, contrast=0):
    """Adjust brightness and contrast"""
    if brightness != 0:
        if brightness > 0:
            shadow = brightness
            highlight = 255
        else:
            shadow = 0
            highlight = 255 + brightness
        alpha_b = (highlight - shadow) / 255
        gamma_b = shadow
        image = cv2.addWeighted(image, alpha_b, image, 0, gamma_b)
    
    if contrast != 0:
        alpha_c = (contrast + 100) / 100
        image = cv2.convertScaleAbs(image, alpha=alpha_c, beta=0)
    
    return image

def add_gaussian_noise(image, mean=0, std=25):
    """Add Gaussian noise to simulate sonar speckle"""
    noise = np.random.normal(mean, std, image.shape).astype(np.uint8)
    noisy_image = cv2.add(image, noise)
    return noisy_image

def rotate_image(image, bboxes, angle):
    """Rotate image and adjust bboxes"""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    
    # Get rotation matrix
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Rotate image
    rotated_img = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    
    # Rotate bboxes
    rotated_bboxes = []
    for bbox in bboxes:
        x1, y1, x2, y2 = yolo_to_corners(bbox, w, h)
        
        # Get all four corners of bbox
        corners = np.array([
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2]
        ])
        
        # Add ones for homogeneous coordinates
        ones = np.ones(shape=(len(corners), 1))
        corners_ones = np.hstack([corners, ones])
        
        # Transform corners
        transformed_corners = M.dot(corners_ones.T).T
        
        # Get new bounding box
        new_x1 = max(0, int(np.min(transformed_corners[:, 0])))
        new_y1 = max(0, int(np.min(transformed_corners[:, 1])))
        new_x2 = min(w, int(np.max(transformed_corners[:, 0])))
        new_y2 = min(h, int(np.max(transformed_corners[:, 1])))
        
        # Check if bbox is valid
        if new_x2 > new_x1 and new_y2 > new_y1:
            rotated_bbox = corners_to_yolo(new_x1, new_y1, new_x2, new_y2, w, h)
            rotated_bboxes.append(rotated_bbox)
    
    return rotated_img, rotated_bboxes

def apply_blur(image, blur_type='gaussian'):
    """Apply blur to simulate different sonar qualities"""
    if blur_type == 'gaussian':
        return cv2.GaussianBlur(image, (5, 5), 0)
    elif blur_type == 'motion':
        kernel_size = 5
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[int((kernel_size - 1) / 2), :] = np.ones(kernel_size)
        kernel /= kernel_size
        return cv2.filter2D(image, -1, kernel)
    return image

def augment_single_image(image, bboxes, class_labels, aug_type):
    """Apply a single augmentation type"""
    h, w = image.shape[:2]
    
    if aug_type == 'flip':
        return horizontal_flip(image, bboxes)
    
    elif aug_type == 'brightness':
        brightness = random.randint(-30, 30)
        aug_img = adjust_brightness_contrast(image, brightness=brightness)
        return aug_img, bboxes
    
    elif aug_type == 'contrast':
        contrast = random.randint(-20, 20)
        aug_img = adjust_brightness_contrast(image, contrast=contrast)
        return aug_img, bboxes
    
    elif aug_type == 'noise':
        std = random.randint(10, 30)
        aug_img = add_gaussian_noise(image, std=std)
        return aug_img, bboxes
    
    elif aug_type == 'rotate':
        angle = random.randint(-15, 15)
        return rotate_image(image, bboxes, angle)
    
    elif aug_type == 'blur_gaussian':
        aug_img = apply_blur(image, 'gaussian')
        return aug_img, bboxes
    
    elif aug_type == 'blur_motion':
        aug_img = apply_blur(image, 'motion')
        return aug_img, bboxes
    
    else:
        return image, bboxes

def augment_dataset(
    dataset_folder="dataset",
    augmentation_factor=3,
    splits=['train']
):
    """
    Augment dataset using OpenCV only
    """
    dataset_path = Path(dataset_folder)
    
    # Available augmentation types
    aug_types = ['flip', 'brightness', 'contrast', 'noise', 'rotate', 'blur_gaussian', 'blur_motion']
    
    for split in splits:
        print(f"\n{'='*60}")
        print(f"Augmenting {split} split...")
        print(f"{'='*60}")
        
        images_path = dataset_path / split / 'images'
        labels_path = dataset_path / split / 'labels'
        
        if not images_path.exists():
            print(f"Warning: {images_path} does not exist. Skipping...")
            continue
        
        # Get all images
        image_files = sorted(list(images_path.glob('*.jpg')))
        
        print(f"Found {len(image_files)} original images")
        print(f"Will create {augmentation_factor} augmented versions per image")
        print(f"Total new images: {len(image_files) * augmentation_factor}")
        
        augmented_count = 0
        
        for img_file in tqdm(image_files, desc=f"Augmenting {split}"):
            # Skip already augmented images
            if '_aug' in img_file.stem:
                continue
            
            # Read image
            image = cv2.imread(str(img_file))
            if image is None:
                continue
            
            # Read corresponding label
            label_file = labels_path / f"{img_file.stem}.txt"
            
            if not label_file.exists():
                continue
            
            bboxes, class_labels = parse_yolo_label(label_file)
            
            if len(bboxes) == 0:
                continue
            
            # Create augmented versions
            for aug_idx in range(augmentation_factor):
                try:
                    # Select random augmentation(s)
                    aug_type = random.choice(aug_types)
                    
                    # Apply augmentation
                    aug_image, aug_bboxes = augment_single_image(
                        image.copy(), 
                        bboxes.copy(), 
                        class_labels.copy(), 
                        aug_type
                    )
                    
                    # Skip if no boxes remain after augmentation
                    if len(aug_bboxes) == 0:
                        continue
                    
                    # Save augmented image
                    aug_img_name = f"{img_file.stem}_aug{aug_idx}.jpg"
                    aug_img_path = images_path / aug_img_name
                    cv2.imwrite(str(aug_img_path), aug_image)
                    
                    # Save augmented label
                    aug_label_name = f"{img_file.stem}_aug{aug_idx}.txt"
                    aug_label_path = labels_path / aug_label_name
                    save_yolo_label(aug_label_path, aug_bboxes, class_labels)
                    
                    augmented_count += 1
                    
                except Exception as e:
                    print(f"\nError augmenting {img_file.name} (version {aug_idx}): {e}")
                    continue
        
        total_images = len(list(images_path.glob('*.jpg')))
        print(f"\n✓ Created {augmented_count} augmented images for {split} split")
        print(f"✓ Total images in {split}: {total_images}")

def main():
    print("="*60)
    print("Boat Detection Dataset Augmentation (OpenCV)")
    print("="*60)
    print("\nUsing OpenCV-only augmentation (no torch/albumentations)")
    
    # Only augment training set
    augment_dataset(
        dataset_folder="dataset",
        augmentation_factor=3,
        splits=['train']
    )
    
    print("\n" + "="*60)
    print("Augmentation Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Review augmented images in dataset/train/images/")
    print("2. Begin training with: python scripts/train_sonar_only.py")

if __name__ == "__main__":
    main()
