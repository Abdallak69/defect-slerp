"""MVTec AD bottle parsing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image

from defectslerp.data.transforms import preprocess_for_classifier, preprocess_for_sd

BOTTLE_DEFECT_CLASSES = ("broken_large", "broken_small", "contamination")
CLASS_NAMES = ("good", *BOTTLE_DEFECT_CLASSES)


@dataclass(frozen=True)
class DatasetItem:
    """A single image path with its class label."""

    path: Path
    label: int
    class_name: str


NormaliseMode = Literal["sd", "imagenet", "none"]


def _sorted_pngs(path: Path) -> list[Path]:
    return sorted(path.glob("*.png"))


def discover_mvtec_root(root: Path, category: str = "bottle") -> Path:
    """Find the directory whose direct child is the requested MVTec category."""
    root = Path(root)
    candidates = [
        root,
        root / "mvtec_anomaly_detection",
        root / "mvtec",
        root / "MVTecAD",
    ]
    for candidate in candidates:
        if (candidate / category / "train" / "good").exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find MVTec category '{category}' under {root}. "
        "Expected a path like data/bottle/train/good or "
        "data/mvtec_anomaly_detection/bottle/train/good."
    )


def load_category(root: Path, category: str = "bottle") -> dict[str, list[Path]]:
    """Parse an MVTec AD category into named file lists."""
    category_root = discover_mvtec_root(root, category) / category
    if not category_root.exists():
        raise FileNotFoundError(f"Category directory not found: {category_root}")

    files: dict[str, list[Path]] = {
        "train_good": _sorted_pngs(category_root / "train" / "good"),
        "test_good": _sorted_pngs(category_root / "test" / "good"),
    }

    for defect in BOTTLE_DEFECT_CLASSES:
        files[f"test_{defect}"] = _sorted_pngs(category_root / "test" / defect)
        files[f"gt_{defect}"] = _sorted_pngs(category_root / "ground_truth" / defect)

    return files


def assert_bottle_counts(files: dict[str, list[Path]]) -> None:
    """Check the stable bottle-level counts without hard-coding subclass counts."""
    train_good = len(files.get("train_good", []))
    test_good = len(files.get("test_good", []))
    defective = sum(len(files.get(f"test_{defect}", [])) for defect in BOTTLE_DEFECT_CLASSES)

    if train_good != 209:
        raise AssertionError(f"Expected 209 train/good images, found {train_good}")
    if test_good != 20:
        raise AssertionError(f"Expected 20 test/good images, found {test_good}")
    if defective != 63:
        raise AssertionError(f"Expected 63 test defect images, found {defective}")


def flatten_split(split: dict[str, list[Path]], class_names: tuple[str, ...] = CLASS_NAMES) -> list[DatasetItem]:
    """Convert a class-keyed split into labelled dataset items."""
    items: list[DatasetItem] = []
    label_by_name = {name: idx for idx, name in enumerate(class_names)}
    for class_name, paths in split.items():
        if class_name not in label_by_name:
            continue
        items.extend(DatasetItem(path=path, label=label_by_name[class_name], class_name=class_name) for path in paths)
    return items


class MVTecBottleDataset:
    """Dataset wrapper for MVTec bottle classification or diffusion preprocessing."""

    def __init__(
        self,
        items: list[DatasetItem],
        resolution: int = 224,
        normalise: NormaliseMode = "imagenet",
        augment: object | None = None,
    ) -> None:
        self.items = items
        self.resolution = resolution
        self.normalise = normalise
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        with Image.open(item.path) as raw:
            image = raw.convert("RGB")

        if self.augment is not None:
            tensor = self.augment(image)
        elif self.normalise == "sd":
            tensor = preprocess_for_sd(image, self.resolution)
        elif self.normalise == "imagenet":
            tensor = preprocess_for_classifier(image, self.resolution)
        elif self.normalise == "none":
            tensor = image
        else:
            raise ValueError(f"Unknown normalise mode: {self.normalise}")

        return {
            "image": tensor,
            "label": item.label,
            "path": str(item.path),
            "class_name": item.class_name,
        }
