"""
Model evaluation module - PyTorch Version
Computes: accuracy, confusion matrix, classification report, Grad-CAM
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from torchvision import transforms
from utils import load_config
from dataset_utils import create_dataloaders
from model_builder import build_model


def evaluate_model(model, dataloader, class_names, device, save_dir="results"):
    """
    Evaluate the trained model
    """
    model.eval()
    os.makedirs(save_dir, exist_ok=True)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Convert to numpy
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    # Classification report
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )
    print("\nClassification Report")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, save_path=f"{save_dir}/confusion_matrix.png")

    # Save classification report
    with open(f"{save_dir}/classification_report.txt", "w") as f:
        f.write(classification_report(y_true, y_pred, target_names=class_names))

    accuracy = np.mean(y_true == y_pred)
    print(f"\n✅ Test Accuracy: {accuracy:.4f}")

    return {
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def plot_confusion_matrix(cm, class_names, save_path=None):
    """Simple confusion matrix plot"""
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(cm, cmap="Blues")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")

    plt.title("Confusion Matrix")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"✅ Saved confusion matrix to {save_path}")

    plt.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)

    # Load dataset
    _, _, test_loader, class_names = create_dataloaders(config)

    # Load model
    model = build_model(config)
    model.load_state_dict(torch.load(config["paths"]["best_model"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    evaluate_model(model, test_loader, class_names, device)
