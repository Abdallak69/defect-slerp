import json
from pathlib import Path

from defectslerp.orchestration.data_stage import run_data_stage


def _touch_images(root: Path, rel_dir: str, count: int) -> None:
    target = root / rel_dir
    target.mkdir(parents=True, exist_ok=True)
    for idx in range(count):
        (target / f"{idx:03d}.png").touch()


def _make_fake_bottle(root: Path) -> None:
    bottle = root / "bottle"
    _touch_images(bottle, "train/good", 209)
    _touch_images(bottle, "test/good", 20)
    _touch_images(bottle, "test/broken_large", 20)
    _touch_images(bottle, "test/broken_small", 22)
    _touch_images(bottle, "test/contamination", 21)
    _touch_images(bottle, "ground_truth/broken_large", 20)
    _touch_images(bottle, "ground_truth/broken_small", 22)
    _touch_images(bottle, "ground_truth/contamination", 21)


def test_run_data_stage_writes_seed_splits(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _make_fake_bottle(data_root)
    cfg = {
        "paths": {"data_root": data_root.as_posix(), "output_root": (tmp_path / "outputs").as_posix()},
        "data": {
            "category": "bottle",
            "auto_download": False,
            "k_shot": 5,
            "val_per_class": 3,
            "seeds": [42, 123],
        },
    }

    written = run_data_stage(cfg)

    assert len(written) == 2
    assert written[0].parent == data_root / "splits" / "bottle"
    payload = json.loads(written[0].read_text(encoding="utf-8"))
    assert payload["counts"]["train_good"] == 209
    assert payload["counts"]["test_defective_total"] == 63
    assert len(payload["split"]["train"]["broken_large"]) == 5
    assert len(payload["split"]["val"]["broken_large"]) == 3
    assert len(payload["split"]["test"]["good"]) == 20
    assert payload["split"]["test"]["good"][0].startswith("test/good/")
