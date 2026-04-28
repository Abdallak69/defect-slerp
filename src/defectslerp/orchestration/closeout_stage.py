"""Terminal pipeline stamp after ``publish`` (optional catalog checks)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.publish_stage import resolve_publish_root


def resolve_closeout_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_closeout.json`` (default: ``<output_root>/closeout``)."""
    ccfg = cfg.get("closeout") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(ccfg.get("out_dir", "closeout")).strip() or "closeout"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _publish_manifest_path(cfg: dict[str, Any]) -> Path:
    pcfg = cfg.get("publish") or {}
    name = str(pcfg.get("manifest_filename", "run_publish.json")).strip() or "run_publish.json"
    return resolve_publish_root(cfg) / name


def run_closeout_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_closeout.json`` with finish time and optional publish-catalog snapshot."""
    ccfg = cfg.get("closeout") or {}
    root = resolve_closeout_root(cfg)
    out_name = str(ccfg.get("manifest_filename", "run_closeout.json")).strip() or "run_closeout.json"
    out_path = root / out_name

    if ccfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
        }

    publish_path = _publish_manifest_path(cfg)
    publish_catalog: dict[str, Any] | None = None
    catalog_complete: bool | None = None

    if publish_path.is_file():
        try:
            pub = json.loads(publish_path.read_text(encoding="utf-8"))
            np = pub.get("n_present")
            nt = pub.get("n_total")
            if isinstance(np, int) and isinstance(nt, int) and nt > 0:
                catalog_complete = np == nt
            publish_catalog = {
                "n_present": np,
                "n_total": nt,
                "strict": pub.get("strict"),
            }
        except (json.JSONDecodeError, OSError, TypeError):
            publish_catalog = None
            catalog_complete = None

    if ccfg.get("require_publish_manifest", False) and not publish_path.is_file():
        raise FileNotFoundError(
            f"Missing {publish_path}. Run `make publish` first, or set "
            "`closeout.require_publish_manifest: false`."
        )

    if ccfg.get("require_full_catalog", False) and catalog_complete is not True:
        raise RuntimeError(
            "closeout.require_full_catalog: publish catalog must be complete (n_present == n_total) "
            "and publish manifest must be readable."
        )

    payload: dict[str, Any] = {
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_seed": cfg.get("seed"),
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "publish_manifest_path": publish_path.as_posix() if publish_path.is_file() else None,
        "publish_catalog": publish_catalog,
        "catalog_complete": catalog_complete,
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "catalog_complete": catalog_complete,
    }
