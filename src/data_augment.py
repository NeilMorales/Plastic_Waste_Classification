# optional: helper to preview augmentations using torchvision transforms
from .preprocessing import get_train_transforms
from PIL import Image
import matplotlib.pyplot as plt


def show_augmented_samples(image_path, num=6, img_size=224, cfg=None):
    img = Image.open(image_path).convert('RGB')
    t = get_train_transforms(img_size, cfg)
    fig, axes = plt.subplots(1, num, figsize=(num*3,3))
    for i in range(num):
        im_t = t(img)
        im = im_t.permute(1,2,0).numpy()
        im = (im - im.min()) / (im.max()-im.min())
        axes[i].imshow(im)
        axes[i].axis('off')
    plt.show()