from PIL import Image

from defectslerp.data.transforms import (
    build_classical_augmentations,
    preprocess_for_classifier,
    preprocess_for_sd,
)


def test_preprocess_for_sd_shape_and_range() -> None:
    img = Image.new("RGB", (900, 900), color=(128, 64, 32))

    tensor = preprocess_for_sd(img, size=64)

    assert tuple(tensor.shape) == (3, 64, 64)
    assert float(tensor.min()) >= -1.0
    assert float(tensor.max()) <= 1.0


def test_preprocess_for_classifier_shape() -> None:
    img = Image.new("RGB", (900, 900), color=(128, 64, 32))

    tensor = preprocess_for_classifier(img, size=64)

    assert tuple(tensor.shape) == (3, 64, 64)


def test_classical_augmentation_shape() -> None:
    img = Image.new("RGB", (900, 900), color=(128, 64, 32))

    tensor = build_classical_augmentations(size=64)(img)

    assert tuple(tensor.shape) == (3, 64, 64)
