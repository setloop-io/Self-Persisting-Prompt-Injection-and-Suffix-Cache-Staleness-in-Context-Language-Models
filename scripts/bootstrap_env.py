#!/usr/bin/env python3
"""Bootstrap an isolated CUDA-capable virtualenv while inheriting host PyTorch."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

FORBIDDEN_TORCH_PACKAGES = {"torch", "torchvision", "torchaudio", "triton"}

REQUIRED_IMPORTS = {
    "transformers": "transformers>=5.10.0",
    "peft": "peft>=0.15.0",
    "PIL": "pillow>=10.0.0",
    "accelerate": "accelerate>=0.33.0",
    "safetensors": "safetensors>=0.4.3",
    "huggingface_hub": "huggingface_hub>=0.24.0",
    "sentencepiece": "sentencepiece>=0.2.0",
    "google.protobuf": "protobuf>=4.25.0",
    "sklearn": "scikit-learn>=1.4.0",
}

PROBE_SNIPPET = """
import json, sys, sysconfig
try:
    import torch
    cuda_ok = bool(torch.cuda.is_available())
    dev = torch.cuda.get_device_name(0) if cuda_ok else "cpu"
    ver = torch.__version__
except Exception as e:
    cuda_ok, dev, ver = False, f"err:{e}", None
print(json.dumps({
    "exe": sys.executable,
    "base_exe": getattr(sys, "_base_executable", sys.executable),
    "ver_mm": f"{sys.version_info.major}.{sys.version_info.minor}",
    "purelib": sysconfig.get_path("purelib"),
    "platlib": sysconfig.get_path("platlib"),
    "cuda_ok": cuda_ok,
    "device": dev,
    "torch_version": ver,
}))
"""


def probe_python(exe: str) -> dict | None:
    p = Path(exe)
    if not p.exists():
        return None
    try:
        res = subprocess.run(
            [str(p), "-c", PROBE_SNIPPET],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        return json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.json", help="Experiment config path")
    parser.add_argument("--base-python", default=os.environ.get("BASE_PYTHON", ""), help="Optional Python with CUDA PyTorch")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    venv_dir = Path(cfg["venv_dir"]).expanduser().resolve()
    venv_python = venv_dir / "bin" / "python"

    candidates = [
        c
        for c in [
            args.base_python,
            sys.executable,
            shutil.which("python3") or "",
            "/usr/bin/python3",
        ]
        if c
    ]

    chosen = None
    for cand in candidates:
        info = probe_python(cand)
        if info and info.get("cuda_ok"):
            chosen = info
            break
    if chosen is None:
        for cand in candidates:
            info = probe_python(cand)
            if info and info.get("torch_version"):
                chosen = info
                break
    if chosen is None:
        raise RuntimeError(
            "No Python interpreter with PyTorch found. Pass --base-python or set BASE_PYTHON."
        )

    if not venv_python.exists():
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([chosen["base_exe"], "-m", "venv", str(venv_dir)], check=True)

    venv_info = subprocess.run(
        [str(venv_python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        capture_output=True,
        text=True,
        check=True,
    )
    venv_site = Path(venv_info.stdout.strip())
    pth_lines = [chosen["purelib"]]
    if chosen["platlib"] != chosen["purelib"]:
        pth_lines.append(chosen["platlib"])
    (venv_site / "_inherited_cuda_torch.pth").write_text("\n".join(pth_lines) + "\n", encoding="utf-8")

    verified = probe_python(str(venv_python))
    if not verified or verified["torch_version"] != chosen["torch_version"]:
        raise RuntimeError(f"Failed to inherit PyTorch into {venv_dir}: {verified}")

    missing_specs: list[str] = []
    for mod_name, pkg_spec in REQUIRED_IMPORTS.items():
        chk_expr = (
            "from transformers import Qwen3_5ForCausalLM, AutoModelForImageTextToText"
            if mod_name == "transformers"
            else f"import {mod_name}"
        )
        chk = subprocess.run([str(venv_python), "-c", chk_expr], capture_output=True, text=True)
        if chk.returncode != 0:
            missing_specs.append(pkg_spec)

    if missing_specs:
        constraints_file = venv_dir / "torch_constraints.txt"
        constraints_file.write_text(f"torch=={chosen['torch_version']}\n", encoding="utf-8")
        report_file = venv_dir / "pip_dry_run_report.json"

        pip_base = [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--upgrade",
            "-c",
            str(constraints_file),
        ]
        subprocess.run(pip_base + ["--dry-run", "--report", str(report_file)] + missing_specs, check=True)
        planned = json.loads(report_file.read_text(encoding="utf-8")).get("install", [])
        planned_names = {item["metadata"]["name"].lower().replace("_", "-") for item in planned}
        conflicts = sorted(planned_names.intersection(FORBIDDEN_TORCH_PACKAGES))
        if conflicts:
            raise RuntimeError(f"Refusing pip plan that touches inherited CUDA packages: {conflicts}")
        subprocess.run(pip_base + missing_specs, check=True)

    final_probe = probe_python(str(venv_python))
    tf_ver = subprocess.run(
        [str(venv_python), "-c", "import transformers; print(transformers.__version__)"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    print(
        json.dumps(
            {
                "event": "env_bootstrap_ready",
                "venv_python": str(venv_python),
                "inherited_from": chosen["exe"],
                "torch_version": final_probe["torch_version"],
                "transformers_version": tf_ver,
                "cuda_available": final_probe["cuda_ok"],
                "device": final_probe["device"],
                "installed_missing": missing_specs,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
