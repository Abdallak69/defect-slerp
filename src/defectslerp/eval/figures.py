"""Figure-building entrypoints for the paper."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def build_qualitative_grid(
    pairs: list[tuple[Path, Path]],
    alphas: list[float],
    out_path: Path,
    pipeline_outputs: dict[str, list[Path]],
) -> None:
    """Build the F1/F3 qualitative interpolation grid."""
    if not pairs:
        raise ValueError("At least one source pair is required for a qualitative grid.")
    if not pipeline_outputs:
        raise ValueError("At least one pipeline output list is required.")

    thumb = 128
    pad = 10
    label_h = 24
    font = ImageFont.load_default()
    rows: list[tuple[str, Path | None, list[Path], Path | None]] = []

    for pair_idx, (src_a, src_b) in enumerate(pairs):
        for pipeline_name, outputs in sorted(pipeline_outputs.items()):
            n_alpha = len(alphas)
            start = pair_idx * n_alpha
            rows.append((pipeline_name, src_a, outputs[start : start + n_alpha], src_b))

    columns = 2 + len(alphas)
    width = pad + columns * (thumb + pad)
    height = label_h + pad + len(rows) * (thumb + label_h + pad)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    headers = ["src A", *[f"a={a:.2f}" for a in alphas], "src B"]
    for col, header in enumerate(headers):
        x = pad + col * (thumb + pad)
        draw.text((x, pad // 2), header, fill="black", font=font)

    for row_idx, (pipeline_name, src_a, outputs, src_b) in enumerate(rows):
        y = label_h + pad + row_idx * (thumb + label_h + pad)
        draw.text((pad, y - label_h + 4), pipeline_name, fill="black", font=font)
        row_paths = [src_a, *outputs, src_b]
        for col, path in enumerate(row_paths):
            x = pad + col * (thumb + pad)
            if path is not None and Path(path).is_file():
                with Image.open(path) as raw:
                    img = raw.convert("RGB")
                    img.thumbnail((thumb, thumb))
                    canvas.paste(img, (x + (thumb - img.width) // 2, y + (thumb - img.height) // 2))
            else:
                draw.rectangle((x, y, x + thumb, y + thumb), outline="gray")
                draw.text((x + 8, y + thumb // 2 - 6), "missing", fill="gray", font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def build_macro_f1_chart(
    results_csv: Path,
    out_path: Path,
    *,
    title: str | None = None,
) -> dict[str, Any]:
    """Bar chart of mean test macro-F1 per experimental condition from ``results.csv``."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for figures (install eval extras: pip install -e '.[eval]')."
        ) from exc

    rows: list[dict[str, str]] = []
    with results_csv.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(dict(row))

    if not rows:
        raise ValueError(f"No data rows in {results_csv}")

    by_cond: dict[str, list[float]] = {}
    for row in rows:
        cond = str(row.get("condition", "")).strip() or "unknown"
        mf = float(row["macro_f1"])
        by_cond.setdefault(cond, []).append(mf)

    labels = sorted(by_cond.keys())
    means = [statistics.mean(by_cond[k]) for k in labels]
    stds = [
        statistics.stdev(by_cond[k]) if len(by_cond[k]) > 1 else 0.0 for k in labels
    ]

    fig_w = max(5.0, len(labels) * 1.1)
    fig, ax = plt.subplots(figsize=(fig_w, 3.8))
    x = range(len(labels))
    ax.bar(list(x), means, yerr=stds, capsize=4, color="steelblue", ecolor="gray", alpha=0.9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Mean macro-F1 (± s.d. across seeds)")
    ax.set_title(title or "Classifier macro-F1 by condition")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return {
        "conditions": labels,
        "mean_macro_f1": means,
        "std_macro_f1": stds,
        "n_rows_csv": len(rows),
        "out_path": out_path.as_posix(),
    }


def build_per_class_heatmap(results_csv: Path, out_path: Path) -> None:
    """Build the optional F5 per-class heatmap."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib and numpy are required for figures (install eval extras: pip install -e '.[eval]')."
        ) from exc

    rows: list[dict[str, str]] = []
    with results_csv.open(encoding="utf-8", newline="") as fh:
        rows.extend(dict(row) for row in csv.DictReader(fh))
    if not rows:
        raise ValueError(f"No data rows in {results_csv}")

    values: dict[str, dict[str, list[float]]] = {}
    class_names: set[str] = set()
    for row in rows:
        condition = str(row.get("condition", "")).strip() or "unknown"
        extracted = _extract_per_class_f1(row)
        for class_name, score in extracted.items():
            values.setdefault(condition, {}).setdefault(class_name, []).append(score)
            class_names.add(class_name)

    if not class_names:
        raise ValueError(
            "No per-class F1 columns found. Expected `per_class` JSON or columns named `<class>_f1`."
        )

    conditions = sorted(values)
    classes = sorted(class_names)
    matrix = np.asarray(
        [
            [statistics.mean(values.get(cond, {}).get(cls, [float("nan")])) for cls in classes]
            for cond in conditions
        ],
        dtype=float,
    )

    fig_w = max(5.0, len(classes) * 1.1)
    fig_h = max(2.8, len(conditions) * 0.6 + 1.4)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_yticks(range(len(conditions)))
    ax.set_yticklabels(conditions)
    ax.set_title("Per-class F1 by condition")
    for i, _cond in enumerate(conditions):
        for j, _cls in enumerate(classes):
            val = matrix[i, j]
            label = "—" if np.isnan(val) else f"{val:.2f}"
            ax.text(j, i, label, ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, label="F1")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _extract_per_class_f1(row: dict[str, str]) -> dict[str, float]:
    out: dict[str, float] = {}
    raw = row.get("per_class")
    if raw:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {}
        if isinstance(payload, dict):
            for class_name, metrics in payload.items():
                if isinstance(metrics, dict) and "f1-score" in metrics:
                    out[str(class_name)] = float(metrics["f1-score"])
    for key, value in row.items():
        if key.endswith("_f1") and value not in {"", None}:
            out[key.removesuffix("_f1")] = float(value)
    return out
