import os
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import numpy as np
import json
import random

def get_transforms(config):
    img_h = config["preprocessing"]["img_height"]
    img_w = config["preprocessing"]["img_width"]
    norm_type = config["preprocessing"]["normalization"]

    if norm_type == "imagenet":
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    else:
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]

    train_t = [
        transforms.Resize((img_h, img_w)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ]
    if config["augmentation"]["enabled"]:
        train_t.insert(0, transforms.RandomHorizontalFlip())
        train_t.insert(0, transforms.RandomRotation(config["augmentation"]["rotation_range"]))

    val_test_t = [
        transforms.Resize((img_h, img_w)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ]
    return transforms.Compose(train_t), transforms.Compose(val_test_t)

def create_dataloaders(config):
    dataset_path = config["dataset"]["root_dir"]
    batch_size = config["training"]["batch_size"]
    seed = config["dataset"]["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    train_tf, test_tf = get_transforms(config)

    full_dataset = datasets.ImageFolder(dataset_path, transform=train_tf)
    class_names = full_dataset.classes

    total_size = len(full_dataset)
    train_split = config["dataset"]["train_split"]
    val_split = config["dataset"]["val_split"]
    test_split = config["dataset"]["test_split"]

    train_size = int(train_split * total_size)
    val_size = int(val_split * total_size)
    test_size = total_size - train_size - val_size

    train_set, val_set, test_set = random_split(full_dataset, [train_size, val_size, test_size])

    val_set.dataset.transform = test_tf
    test_set.dataset.transform = test_tf

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)

    labels_path = config["paths"]["labels_file"]
    os.makedirs(os.path.dirname(labels_path), exist_ok=True)
    with open(labels_path, "w") as f:
        json.dump(class_names, f, indent=4)

    return train_loader, val_loader, test_loader, class_names
