import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from defectslerp.augmentation.generate import save_with_metadata


def test_save_with_metadata_writes_pngs_and_jsonl(tmp_path: Path) -> None:
    images = [
        Image.new("RGB", (8, 8), color=(255, 0, 0)),
        torch.ones(3, 8, 8),
        np.zeros((8, 8, 3), dtype=np.uint8),
    ]
    next_id = save_with_metadata(images, [{"a": 1}, {"b": 2}, {"c": 3}], tmp_path, starting_id=7)

    assert next_id == 10
    assert (tmp_path / "synthetic_000007.png").is_file()
    rows = [
        json.loads(line)
        for line in (tmp_path / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["id"] for row in rows] == [7, 8, 9]
    assert rows[0]["output_path"].endswith("synthetic_000007.png")
