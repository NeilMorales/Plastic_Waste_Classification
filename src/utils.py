"""
Utility functions for plastic waste classification project
"""

import torch

def get_device():
    """
    Returns the available device: CUDA if GPU is available, else CPU.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


import os
import yaml
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import logging

def setup_logging(log_dir="logs"):
    """Setup logging configuration"""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"training_{timestamp}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def load_config(config_path="config/config.yaml"):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def save_config(config, save_path):
    """Save configuration to YAML file"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

def create_directories(config):
    """Create necessary directories for the project"""
    dirs = [
        config['paths']['models_dir'],
        config['paths']['checkpoint_dir'],
        config['paths']['final_dir'],
        config['paths']['deployment_dir'],
        config['paths']['history_dir'],
        config['paths']['logs_dir'],
        config['paths']['results_dir']
    ]
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    print(f"✓ Created directory structure")
    print(f"  - Checkpoints: {config['paths']['checkpoint_dir']}")
    print(f"  - Final models: {config['paths']['final_dir']}")
    print(f"  - Deployment: {config['paths']['deployment_dir']}")
    print(f"  - History: {config['paths']['history_dir']}")

def get_class_names(config):
    """Get class names from config"""
    return config['dataset']['classes']

def save_history(history, save_path):
    """Save training history to JSON"""
    history_dict = {key: [float(val) for val in values] 
                   for key, values in history.history.items()}
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(history_dict, f, indent=4)
    print(f"Training history saved to {save_path}")

def load_history(history_path):
    """Load training history from JSON"""
    with open(history_path, 'r') as f:
        history = json.load(f)
    return history

def plot_training_history(history, save_path=None):
    """Plot training history (loss and accuracy)"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    axes[0].plot(history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Plot accuracy
    axes[1].plot(history['accuracy'], label='Training Accuracy', linewidth=2)
    axes[1].plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[1].set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
    
    plt.show()

def plot_confusion_matrix(cm, class_names, save_path=None):
    """Plot confusion matrix"""
    plt.figure(figsize=(12, 10))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create heatmap
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage'}, linewidths=0.5)
    
    plt.title('Confusion Matrix (Normalized)', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()

def save_classification_report(report_dict, class_names, save_path):
    """Save classification report to text file"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("CLASSIFICATION REPORT - PLASTIC WASTE CLASSIFICATION\n")
        f.write("="*70 + "\n\n")
        
        # Per-class metrics
        f.write(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}\n")
        f.write("-"*70 + "\n")
        
        for i, class_name in enumerate(class_names):
            if str(i) in report_dict:
                metrics = report_dict[str(i)]
                f.write(f"{class_name:<15} {metrics['precision']:<12.4f} "
                       f"{metrics['recall']:<12.4f} {metrics['f1-score']:<12.4f} "
                       f"{metrics['support']:<10.0f}\n")
        
        f.write("\n" + "-"*70 + "\n")
        
        # Overall metrics
        f.write(f"\n{'Accuracy':<15} {report_dict['accuracy']:<12.4f}\n")
        f.write(f"{'Macro Avg':<15} Precision: {report_dict['macro avg']['precision']:.4f}, "
               f"Recall: {report_dict['macro avg']['recall']:.4f}, "
               f"F1: {report_dict['macro avg']['f1-score']:.4f}\n")
        f.write(f"{'Weighted Avg':<15} Precision: {report_dict['weighted avg']['precision']:.4f}, "
               f"Recall: {report_dict['weighted avg']['recall']:.4f}, "
               f"F1: {report_dict['weighted avg']['f1-score']:.4f}\n")
        
        f.write("\n" + "="*70 + "\n")
    
    print(f"Classification report saved to {save_path}")

def format_time(seconds):
    """Format seconds to human readable time"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

def get_model_summary_string(model):
    """Get model summary as string"""
    from io import StringIO
    stream = StringIO()
    model.summary(print_fn=lambda x: stream.write(x + '\n'))
    return stream.getvalue()

def save_model_summary(model, save_path):
    """Save model summary to text file"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    summary = get_model_summary_string(model)
    
    with open(save_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("MODEL ARCHITECTURE SUMMARY\n")
        f.write("="*70 + "\n\n")
        f.write(summary)
    
    print(f"Model summary saved to {save_path}")

def count_parameters(model):
    """Count total and trainable parameters"""
    total_params = model.count_params()
    trainable_params = sum([np.prod(w.shape) for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': non_trainable_params
    }

def print_dataset_info(train_gen, val_gen, test_gen=None):
    """Print dataset split information"""
    print("\n" + "="*50)
    print("DATASET INFORMATION")
    print("="*50)
    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    if test_gen:
        print(f"Test samples: {test_gen.samples}")
    print(f"Number of classes: {len(train_gen.class_indices)}")
    print(f"Classes: {list(train_gen.class_indices.keys())}")
    print("="*50 + "\n")

def save_labels_mapping(class_indices, save_path):
    """
    Save class indices to labels mapping as JSON
    
    Args:
        class_indices: Dictionary mapping class names to indices
        save_path: Path to save JSON file
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Create both index->label and label->index mappings
    labels_data = {
        "index_to_label": {str(idx): label for label, idx in class_indices.items()},
        "label_to_index": class_indices,
        "num_classes": len(class_indices)
    }
    
    with open(save_path, 'w') as f:
        json.dump(labels_data, f, indent=4)
    
    print(f"✓ Labels mapping saved to {save_path}")

def load_labels_mapping(labels_path):
    """Load labels mapping from JSON"""
    with open(labels_path, 'r') as f:
        labels_data = json.load(f)
    return labels_data

def save_checkpoint(model, optimizer, epoch, loss, path):
    """
    Save a complete checkpoint (model + optimizer + epoch + loss)
    Useful if you want to resume training later.
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    torch.save(checkpoint, path)
    print(f"✅ Checkpoint saved at: {path}")

def save_best_model(model, path):
    """
    Save only the model weights when validation accuracy improves.
    """
    torch.save(model.state_dict(), path)
    print(f"🏆 Best model saved at: {path}")