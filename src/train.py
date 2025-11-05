import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from utils import load_config, get_device, save_best_model, save_checkpoint
from dataset_utils import create_dataloaders
from model_builder import build_model
import os

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    epoch_loss, correct, total = 0, 0, 0
    for images, labels in tqdm(loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * labels.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return epoch_loss / total, correct / total

def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    epoch_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validating", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            epoch_loss += loss.item() * labels.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return epoch_loss / total, correct / total

def main():
    config = load_config("config/config.yaml")
    device = get_device()
    print(f"Using device: {device}")

    # Load data
    train_loader, val_loader, _, class_names = create_dataloaders(config)

    # Build model
    model = build_model(config).to(device)

    # Loss & optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config["training"]["initial_learning_rate"])

    best_val_acc = 0
    patience_counter = 0
    patience_limit = config["training"]["early_stopping"]["patience"]

    for epoch in range(1, config["training"]["epochs"] + 1):
        print(f"\nEpoch {epoch}/{config['training']['epochs']}")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")

        # Save last checkpoint
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            loss=val_loss,
            path=config["paths"]["last_model"]
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_best_model(model, config["paths"]["best_model"])
            print("✅ Best model saved!")
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if config["training"]["early_stopping"]["enabled"] and patience_counter >= patience_limit:
            print("⛔ Early stopping triggered!")
            break

    print("🎉 Training finished.")

if __name__ == "__main__":
    main()
