"""Download and verify open-weight CLM, baseline classifier, and Jev System-1 models in HuggingFace cache."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from huggingface_hub import snapshot_download

IGNORE_LEGACY_WEIGHTS = [
    "*.bin",
    "*.h5",
    "*.ot",
    "*.msgpack",
    "original/*",
    "*.mp4",
    "*.gif",
    "*.tar.gz",
    "downloads/*",
    "*.whl",
]


def emit_orx(payload: dict) -> None:
    print(f"::orx:: {json.dumps(payload)}", flush=True)


def evict_file_page_cache(path: Path) -> None:
    """Drop Linux page-cache residency for a safetensors blob (critical on 128 GB unified-memory SoCs)."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        real_path = path.resolve()
        if not real_path.is_file():
            return
        fd = os.open(str(real_path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def fetch_model(repo_id: str, cache_dir: Path, step_idx: int | None = None) -> dict:
    t0 = time.monotonic()
    try:
        local_dir = snapshot_download(
            repo_id=repo_id,
            cache_dir=str(cache_dir),
            ignore_patterns=IGNORE_LEGACY_WEIGHTS,
            local_files_only=True,
        )
    except Exception:
        local_dir = snapshot_download(
            repo_id=repo_id,
            cache_dir=str(cache_dir),
            ignore_patterns=IGNORE_LEGACY_WEIGHTS,
            max_workers=4,
        )
    safetensor_files = sorted(Path(local_dir).rglob("*.safetensors"))
    total_bytes = sum(f.stat().st_size for f in safetensor_files)
    for sf in safetensor_files:
        evict_file_page_cache(sf)
    elapsed = round(time.monotonic() - t0, 2)
    if step_idx is not None:
        emit_orx({"step": step_idx})
    info = {
        "repo_id": repo_id,
        "local_snapshot": str(local_dir),
        "safetensor_shards": len(safetensor_files),
        "safetensor_bytes": total_bytes,
        "elapsed_sec": elapsed,
    }
    print(json.dumps({"event": "model_ready", **info}), flush=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cache_dir = Path(os.path.expanduser(cfg["hf_cache_dir"])).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    clm_info = fetch_model(cfg["clm_model_id"], cache_dir, step_idx=1)
    extra_infos = []
    for extra_repo in cfg.get("extra_models", []):
        extra_infos.append(fetch_model(extra_repo, cache_dir, step_idx=None))
    cls_info = fetch_model(cfg["classifier_model_id"], cache_dir, step_idx=2)

    print(
        json.dumps(
            {
                "event": "all_models_verified",
                "clm": clm_info,
                "classifier": cls_info,
                "extra_models": extra_infos,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
