"""
Simple demo script to test your trained plastic classification model
"""

import torch
import numpy as np
from PIL import Image
import json
import os
from model_builder import build_model
from utils import load_config
from preprocessing import preprocess_image_pil

def load_trained_model(config):
    """Load the trained model"""
    model = build_model(config)
    model.load_state_dict(torch.load(config["paths"]["best_model"], map_location='cpu'))
    model.eval()
    return model

def predict_image(model, image_path, class_names):
    """Predict a single image"""
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    input_tensor = preprocess_image_pil(image)
    
    # Make prediction
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs[0], dim=0)
        
    # Get top prediction
    top_prob, top_idx = torch.max(probabilities, 0)
    predicted_class = class_names[top_idx.item()]
    confidence = top_prob.item()
    
    return predicted_class, confidence, probabilities.numpy()

def main():
    print("🔥 Plastic Classification Demo")
    print("=" * 40)
    
    # Load config and model
    config = load_config("config/config.yaml")
    model = load_trained_model(config)
    
    # Load class names
    labels_file = config["paths"]["labels_file"]
    if os.path.exists(labels_file):
        with open(labels_file, 'r') as f:
            class_names = json.load(f)
    else:
        # Fallback to config classes
        class_names = config["dataset"]["classes"]
    
    print(f"✅ Model loaded successfully!")
    print(f"📊 Classes: {class_names}")
    print()
    
    # Interactive testing
    while True:
        image_path = input("Enter image path (or 'quit' to exit): ").strip()
        
        if image_path.lower() == 'quit':
            break
            
        if not os.path.exists(image_path):
            print("❌ File not found!")
            continue
            
        try:
            predicted_class, confidence, all_probs = predict_image(model, image_path, class_names)
            
            print(f"\n🎯 Prediction: {predicted_class}")
            print(f"🔥 Confidence: {confidence:.2%}")
            print("\n📊 All probabilities:")
            for i, (cls, prob) in enumerate(zip(class_names, all_probs)):
                print(f"  {i+1}. {cls}: {prob:.2%}")
            print("-" * 40)
            
        except Exception as e:
            print(f"❌ Error processing image: {e}")

if __name__ == "__main__":
    main()