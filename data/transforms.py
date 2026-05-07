# data/transforms.py

import io
import random
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode


class RandomJPEGCompression:
    """
    Re-encode PIL image with random JPEG quality.
    """
    def __init__(self, quality_min=40, quality_max=100, p=0.5):
        self.quality_min = quality_min
        self.quality_max = quality_max
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        quality = random.randint(self.quality_min, self.quality_max)

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        out = Image.open(buffer).convert("RGB")
        return out


class RandomResizeRestore:
    """
    Downsample then upsample back to target size.
    Simulates resizing / resampling artifacts.
    """
    def __init__(self, target_size=224, scale_min=0.5, scale_max=0.9, p=0.3):
        self.target_size = target_size
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        scale = random.uniform(self.scale_min, self.scale_max)
        down_size = max(32, int(self.target_size * scale))

        img = img.resize((down_size, down_size), Image.Resampling.BILINEAR)
        img = img.resize((self.target_size, self.target_size), Image.Resampling.BILINEAR)
        return img


def build_train_pil_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomApply([
            transforms.ColorJitter(
                brightness=0.10,
                contrast=0.10,
                saturation=0.10,
                hue=0.02,
            )
        ], p=0.3),

        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))
        ], p=0.3),

        RandomJPEGCompression(quality_min=40, quality_max=100, p=0.5),

        RandomResizeRestore(target_size=image_size, scale_min=0.5, scale_max=0.9, p=0.3),
    ])


def build_eval_pil_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
    ])