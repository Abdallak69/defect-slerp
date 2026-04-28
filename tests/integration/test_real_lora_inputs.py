import os
from pathlib import Path

import pytest

from defectslerp.diffusion.lora import build_train_dataloader
from defectslerp.orchestration.lora_stage import lora_items_from_split

pytestmark = pytest.mark.real_data


def _require_real_data() -> None:
    if os.environ.get("DEFECTSLERP_REQUIRE_REAL_DATA") != "1":
        pytest.skip("Set DEFECTSLERP_REQUIRE_REAL_DATA=1 or run `make test-data`.")


def test_real_lora_items_use_only_kshot_defects() -> None:
    _require_real_data()
    items = lora_items_from_split(Path("data/splits/bottle/seed_42.json"))

    assert len(items) == 15
    assert {defect_class for _, defect_class in items} == {
        "broken_large",
        "broken_small",
        "contamination",
    }
    assert all(path.exists() for path, _ in items)


def test_real_lora_dataloader_returns_sd_normalized_batch() -> None:
    _require_real_data()
    items = lora_items_from_split(Path("data/splits/bottle/seed_42.json"))
    dataloader = build_train_dataloader(items, resolution=512, batch_size=2, seed=42)

    batch = next(iter(dataloader))

    assert tuple(batch["pixel_values"].shape) == (2, 3, 512, 512)
    assert float(batch["pixel_values"].min()) >= -1.0
    assert float(batch["pixel_values"].max()) <= 1.0
    assert len(batch["prompts"]) == 2
    assert len(batch["paths"]) == 2
