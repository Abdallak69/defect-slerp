"""Synthetic-image provenance records."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class SyntheticRecord:
    """Provenance for one generated synthetic image."""

    id: str
    defect_class: str
    pipeline: str
    alpha: float
    seed: int
    src_a: str
    src_b: str
    output_path: str
    t_strength: int | None = None
    lora_ckpt: str | None = None
    prompt: str | None = None
    clip_sim: float | None = None
    defect_prob: float | None = None
    filter_pass: bool | None = None
    filter_name: str | None = None


def append_jsonl(path: Path, records: list[SyntheticRecord]) -> None:
    """Append synthetic records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL metadata file."""
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
