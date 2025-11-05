import os
from sklearn.model_selection import train_test_split
import glob
import random

def gather_image_paths(dataset_root, classes=None):
    """Return list of (image_path, label_index)"""
    samples = []
    # assume class folders inside dataset_root; if classes list provided, use that order
    if classes:
        class_dirs = [os.path.join(dataset_root, d) for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d))]
        # sort by folder name to maintain numeric ordering if present
        class_dirs = sorted(class_dirs)
    else:
        class_dirs = sorted([os.path.join(dataset_root, d) for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d))])

    class_names = [os.path.basename(p) for p in class_dirs]

    for idx, class_dir in enumerate(class_dirs):
        patterns = os.path.join(class_dir, "*.*")
        for img_path in glob.glob(patterns):
            samples.append((img_path, idx))

    return samples, class_names


def split_samples(samples, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6
    paths = [s[0] for s in samples]
    labels = [s[1] for s in samples]

    # First split train vs temp
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths, labels, test_size=(1.0 - train_ratio), stratify=labels, random_state=seed
    )
    # split temp into val and test
    val_size = val_ratio / (val_ratio + test_ratio)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=(1.0 - val_size), stratify=temp_labels, random_state=seed
    )

    train_samples = list(zip(train_paths, train_labels))
    val_samples = list(zip(val_paths, val_labels))
    test_samples = list(zip(test_paths, test_labels))

    return train_samples, val_samples, test_samples