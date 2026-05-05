import json
import os
from pathlib import Path

import pytest

from defectslerp.data.fewshot import load_split_json, verify_no_leakage
from defectslerp.data.mvtec import assert_bottle_counts, discover_mvtec_root, load_category
from defectslerp.data.transforms import preprocess_for_classifier, preprocess_for_sd

pytestmark = pytest.mark.real_data


def _require_real_data() -> None:
    if os.environ.get("DEFECTSLERP_REQUIRE_REAL_DATA") != "1":
        pytest.skip("Set DEFECTSLERP_REQUIRE_REAL_DATA=1 or run `make test-data`.")


def test_real_mvtec_bottle_counts_and_files() -> None:
    _require_real_data()
    mvtec_root = discover_mvtec_root(Path("data"), "bottle")
    files = load_category(mvtec_root, "bottle")

    assert_bottle_counts(files)
    assert all(path.exists() for paths in files.values() for path in paths)


def test_real_split_jsons_are_written_and_leakage_free() -> None:
    _require_real_data()
    split_dir = Path("data/splits/bottle")
    split_files = sorted(split_dir.glob("seed_*.json"))

    assert {path.name for path in split_files} >= {"seed_42.json", "seed_123.json", "seed_2024.json"}

    for path in split_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        split = load_split_json(path)

        assert payload["counts"]["train_good"] == 209
        assert payload["counts"]["test_good"] == 20
        assert payload["counts"]["test_defective_total"] == 63
        assert all(len(paths) == 5 for paths in split["train"].values())
        assert all(len(paths) == 3 for paths in split["val"].values())
        assert len(split["test"]["good"]) == 20
        verify_no_leakage(split)


def test_real_images_pass_critical_preprocessing() -> None:
    _require_real_data()
    from PIL import Image

    mvtec_root = discover_mvtec_root(Path("data"), "bottle")
    files = load_category(mvtec_root, "bottle")
    sample_path = files["train_good"][0]

    with Image.open(sample_path) as raw:
        image = raw.convert("RGB")
        sd_tensor = preprocess_for_sd(image, size=512)
        classifier_tensor = preprocess_for_classifier(image, size=224)

    assert tuple(sd_tensor.shape) == (3, 512, 512)
    assert float(sd_tensor.min()) >= -1.0
    assert float(sd_tensor.max()) <= 1.0
    assert tuple(classifier_tensor.shape) == (3, 224, 224)
