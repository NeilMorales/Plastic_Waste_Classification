import torch
import torch.nn as nn
from torchvision import models

def build_model(config):
    """
    Build a model based on the configuration.
    
    Args:
        config: Configuration dictionary containing model settings
        
    Returns:
        PyTorch model ready for training
    """
    model_name = config["model"]["architecture"]
    num_classes = config["dataset"]["num_classes"]
    dropout_rate = config["model"]["dropout_rate"]
    pretrained = config["model"]["pretrained_weights"] == "imagenet"
    
    if model_name == "EfficientNetB0":
        # Load EfficientNet-B0
        model = models.efficientnet_b0(pretrained=pretrained)
        
        # Modify the classifier
        num_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, num_classes)
        )
        
        # Freeze base layers if specified
        if not config["model"]["trainable_base"]:
            for param in model.features.parameters():
                param.requires_grad = False
                
    elif model_name == "MobileNetV2":
        # Load MobileNetV2
        model = models.mobilenet_v2(pretrained=pretrained)
        
        # Modify the classifier
        num_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, num_classes)
        )
        
        # Freeze base layers if specified
        if not config["model"]["trainable_base"]:
            for param in model.features.parameters():
                param.requires_grad = False
    else:
        raise ValueError(f"Unsupported model architecture: {model_name}")
    
    return model
