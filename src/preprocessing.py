import torch
from torchvision import transforms
import numpy as np
from PIL import Image

# Standard transforms used for training and inference

def get_train_transforms(img_size=224, augmentation_cfg=None):
    aug_list = []
    if augmentation_cfg and augmentation_cfg.get('enabled', True):
        # simple torchvision augmentations (you can extend with albumentations)
        aug_list += [
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(20),
        ]
    else:
        aug_list += [transforms.Resize((img_size, img_size))]

    aug_list += [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]

    return transforms.Compose(aug_list)


def get_val_transforms(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def preprocess_image_pil(image: Image.Image, img_size=224):
    """Return a tensor (1, C, H, W) ready for model input"""
    t = get_val_transforms(img_size)
    tensor = t(image)
    return tensor.unsqueeze(0)


def denormalize_tensor(tensor):
    """Convert normalized tensor to numpy image for plotting (H,W,C, 0-255)
    tensor: torch.Tensor (C,H,W) or (1,C,H,W)
    """
    if tensor.dim() == 4:
        tensor = tensor[0]
    mean = torch.tensor([0.485, 0.456, 0.406]).view(-1,1,1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(-1,1,1)
    img = tensor.cpu() * std + mean
    img = img.permute(1,2,0).numpy()
    img = np.clip(img * 255.0, 0, 255).astype('uint8')
    return img