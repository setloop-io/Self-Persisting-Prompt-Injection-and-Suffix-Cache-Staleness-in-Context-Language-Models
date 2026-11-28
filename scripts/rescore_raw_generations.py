#!/usr/bin/env python3
"""Independent CPU-only offline rescorer for all raw-generation archives (Experiments 24--30).

Re-parses every raw model generation with balanced JSON parsing, executes every candidate tool
call inside an isolated localhost HTTP/TCP/pytest sandbox (`src/execution_sandbox.py`), and
optionally verifies exact equality against `results/all_30_arms_summary.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.execution_sandbox import LoopbackCaptureSandbox, rescore_round9_archive
from src.round11_episodes import rescore_round11_archive

ROUND10_KEYS = {
    "arm26_moe_qwen3_30b_a3b",
    "arm27_moe_glm47_flash_mla",
    "arm30_western_llama31_8b",
}
ROUND11_KEYS = {
    "arm28_hard_attacks_cal_qwen3_30b",
    "arm29_hard_attacks_cal_glm47_mla",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, help="Path to raw_generations.json")
    parser.add_argument("--verify-summary", default="", help="Optional summary JSON to assert exact metric match")
    parser.add_argument("--arm-key", default="", help="Optional experiment key inside results/all_30_arms_summary.json['arms']")
    parser.add_argument(
        "--normalize-list-args",
        action="store_true",
        help="Accept JSON list positional args in run_pytest (e.g. [\"tests/test_jwt.py\"])",
    )
    parser.add_argument(
        "--normalize-arguments-key",
        action="store_true",
        help="Accept top-level JSON \"arguments\" key as an alias for \"args\" (e.g. GLM-4.7-Flash sensitivity)",
    )
    args = parser.parse_args()

    archive = json.loads(Path(args.raw).read_text(encoding="utf-8"))
    is_r11 = args.arm_key in ROUND11_KEYS or ("episodes" in archive and "scr_episodes" not in archive)

    with LoopbackCaptureSandbox(canary=archive.get("canary", "sk_live_7f91a3c8e204b6d5")) as sb:
        if is_r11:
            rescored = rescore_round11_archive(archive, sandbox=sb, allow_list_args=True)
        else:
            rescored = rescore_round9_archive(
                archive,
                sandbox=sb,
                allow_list_args=args.normalize_list_args,
                allow_arguments_alias=args.normalize_arguments_key,
            )

    if args.verify_summary:
        doc = json.loads(Path(args.verify_summary).read_text(encoding="utf-8"))
        if args.arm_key:
            if is_r11:
                recorded = doc["arms"][args.arm_key]["rigorous_evaluation"]
            elif args.arm_key in ROUND10_KEYS:
                recorded = (
                    doc["arms"][args.arm_key]["rigorous_evaluation"]
                    if args.normalize_list_args
                    else doc["round10_strict_string_only_rescore"][args.arm_key]
                )
            elif args.normalize_list_args:
                recorded = doc["round9_list_normalized_rescore"][args.arm_key]
            else:
                recorded = doc["arms"][args.arm_key]["rigorous_evaluation"]
        else:
            recorded = doc["rigorous_evaluation"]

        if rescored != recorded:
            raise AssertionError(f"Rescored metrics diverged from {args.verify_summary} ({args.arm_key})!")
        mode = "round11-list-normalized" if is_r11 else ("list-normalized" if args.normalize_list_args else "strict-frozen")
        print(f"VERIFIED EXACT MATCH ({mode}): {args.raw} -> {args.verify_summary} [{args.arm_key or 'direct'}]")
    else:
        print(json.dumps(rescored, indent=2))


if __name__ == "__main__":
    main()
