"""Image preprocessing placeholders."""

from __future__ import annotations

from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _ensure_rgb(img: Image.Image) -> Image.Image:
    return img.convert("RGB") if img.mode != "RGB" else img


def preprocess_for_sd(img: Image.Image, size: int = 512):
    """Resize/crop/normalise an image for Stable Diffusion VAE input."""
    transform = transforms.Compose(
        [
            transforms.Lambda(_ensure_rgb),
            transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    return transform(img)


def preprocess_for_classifier(img: Image.Image, size: int = 224):
    """Resize/crop/normalise an image for ImageNet-pretrained classifiers."""
    resize_size = int(round(size * 256 / 224))
    transform = transforms.Compose(
        [
            transforms.Lambda(_ensure_rgb),
            transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transform(img)


def build_classical_augmentations(size: int = 224):
    """Return the classical augmentation pipeline used by condition E1."""
    return transforms.Compose(
        [
            transforms.Lambda(_ensure_rgb),
            transforms.RandomResizedCrop(
                size,
                scale=(0.85, 1.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15, interpolation=InterpolationMode.BICUBIC),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
