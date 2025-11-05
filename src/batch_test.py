"""
Batch testing script for multiple images
"""

import torch
import numpy as np
from PIL import Image
import json
import os
import glob
from model_builder import build_model
from utils import load_config
from preprocessing import preprocess_image_pil

def test_folder(model, folder_path, class_names, max_images=10):
    """Test all images in a folder"""
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(folder_path, ext)))
        image_files.extend(glob.glob(os.path.join(folder_path, ext.upper())))
    
    if not image_files:
        print(f"❌ No images found in {folder_path}")
        return
    
    print(f"🔍 Found {len(image_files)} images")
    test_files = image_files[:max_images]
    
    results = []
    
    for i, image_path in enumerate(test_files, 1):
        try:
            image = Image.open(image_path).convert('RGB')
            input_tensor = preprocess_image_pil(image)
            
            with torch.no_grad():
                outputs = model(input_tensor)
                probabilities = torch.softmax(outputs[0], dim=0)
                
            top_prob, top_idx = torch.max(probabilities, 0)
            predicted_class = class_names[top_idx.item()]
            confidence = top_prob.item()
            
            filename = os.path.basename(image_path)
            results.append({
                'file': filename,
                'prediction': predicted_class,
                'confidence': confidence
            })
            
            print(f"  {i:2d}. {filename:30s} → {predicted_class:20s} ({confidence:.1%})")
            
        except Exception as e:
            print(f"  ❌ Error with {os.path.basename(image_path)}: {e}")
    
    return results

def main():
    print("🔥 Batch Plastic Classification Test")
    print("=" * 50)
    
    # Load config and model
    config = load_config("config/config.yaml")
    model = build_model(config)
    model.load_state_dict(torch.load(config["paths"]["best_model"], map_location='cpu'))
    model.eval()
    
    # Load class names
    labels_file = config["paths"]["labels_file"]
    if os.path.exists(labels_file):
        with open(labels_file, 'r') as f:
            class_names = json.load(f)
    else:
        class_names = config["dataset"]["classes"]
    
    print(f"✅ Model loaded successfully!")
    print(f"📊 Classes: {class_names}")
    print()
    
    # Test options
    print("Choose testing option:")
    print("1. Test a specific folder")
    print("2. Test dataset classes")
    
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == "1":
        folder_path = input("Enter folder path: ").strip()
        if os.path.exists(folder_path):
            test_folder(model, folder_path, class_names)
        else:
            print("❌ Folder not found!")
            
    elif choice == "2":
        dataset_path = config["dataset"]["root_dir"]
        if os.path.exists(dataset_path):
            print(f"\n🔍 Testing samples from each class in {dataset_path}")
            print("-" * 50)
            
            for class_name in os.listdir(dataset_path):
                class_folder = os.path.join(dataset_path, class_name)
                if os.path.isdir(class_folder):
                    print(f"\n📁 Class: {class_name}")
                    test_folder(model, class_folder, class_names, max_images=3)
        else:
            print("❌ Dataset folder not found!")
    
    else:
        print("❌ Invalid choice!")

if __name__ == "__main__":
    main()