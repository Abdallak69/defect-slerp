"""Post-handoff witness: record stable paths and optionally re-verify ``bundle.zip`` SHA-256."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.handoff_stage import resolve_handoff_root


def resolve_witness_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_witness.json`` (default: ``<output_root>/witness``)."""
    wcfg = cfg.get("witness") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(wcfg.get("out_dir", "witness")).strip() or "witness"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _handoff_manifest_path(cfg: dict[str, Any]) -> Path:
    hcfg = cfg.get("handoff") or {}
    sub = str(hcfg.get("subdir", "latest")).strip() or "latest"
    name = str(hcfg.get("manifest_filename", "handoff_manifest.json")).strip() or "handoff_manifest.json"
    return resolve_handoff_root(cfg) / sub / name


def _sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def run_witness_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_witness.json`` after reading the handoff manifest; optionally verify bundle hash."""
    wcfg = cfg.get("witness") or {}
    root = resolve_witness_root(cfg)
    out_name = str(wcfg.get("manifest_filename", "run_witness.json")).strip() or "run_witness.json"
    out_path = root / out_name
    hm = _handoff_manifest_path(cfg)

    if wcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
            "handoff_manifest_path": hm.as_posix(),
        }

    if wcfg.get("require_handoff_manifest", True) and not hm.is_file():
        raise FileNotFoundError(
            f"Missing {hm}. Run `make handoff` first, or set `witness.require_handoff_manifest: false`."
        )

    handoff_data: dict[str, Any] = {}
    if hm.is_file():
        try:
            raw = json.loads(hm.read_text(encoding="utf-8"))
            handoff_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            handoff_data = {}

    dest_dir = handoff_data.get("dest_dir")
    expected_sha = handoff_data.get("sha256")
    hcfg = cfg.get("handoff") or {}
    zip_name = str(hcfg.get("zip_dest_name", "bundle.zip")).strip() or "bundle.zip"
    bundle_path: Path | None = None
    if isinstance(dest_dir, str) and dest_dir.strip():
        bundle_path = Path(dest_dir) / zip_name

    bundle_sha256_verified: bool | None = None
    if wcfg.get("verify_handoff_bundle", True):
        if isinstance(expected_sha, str) and len(expected_sha) == 64:
            if not bundle_path or not bundle_path.is_file():
                raise FileNotFoundError(
                    f"Witness expected {bundle_path} for SHA-256 check. Re-run `make handoff` "
                    "or set `witness.verify_handoff_bundle: false`."
                )
            actual = _sha256_file(bundle_path)
            bundle_sha256_verified = actual == expected_sha
            if not bundle_sha256_verified:
                raise ValueError(
                    f"Witness bundle SHA-256 mismatch (manifest {expected_sha[:12]}… vs disk {actual[:12]}…)."
                )

    payload: dict[str, Any] = {
        "witnessed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_seed": cfg.get("seed"),
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "handoff_manifest_path": hm.as_posix() if hm.is_file() else None,
        "handoff_dest_dir": dest_dir,
        "bundle_zip_path": bundle_path.as_posix() if bundle_path and bundle_path.is_file() else None,
        "sha256_expected": expected_sha if isinstance(expected_sha, str) else None,
        "bundle_sha256_verified": bundle_sha256_verified,
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "bundle_sha256_verified": bundle_sha256_verified,
    }
