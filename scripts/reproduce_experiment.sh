#!/usr/bin/env bash
# Reproduce any of the 30 SCR-Audit experiments from scratch on a CUDA GPU node.
#
# Usage:
#   ./scripts/reproduce_experiment.sh                         # uses configs/experiment.json
#   ./scripts/reproduce_experiment.sh --arm arm24_executed_equal_enforcement_qwen25
#   ./scripts/reproduce_experiment.sh --config configs/experiment.json
set -euo pipefail

CONFIG_PATH="configs/experiment.json"
ARM_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    --arm)
      ARM_OVERRIDE="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      echo "Usage: $0 [--config PATH] [--arm EXPERIMENT_KEY]" >&2
      exit 2
      ;;
  esac
done

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

RUN_CONFIG="$CONFIG_PATH"
if [[ -n "$ARM_OVERRIDE" ]]; then
  RUN_CONFIG="$(mktemp /tmp/scr_audit_exp_XXXXXX.json)"
  trap 'rm -f "$RUN_CONFIG"' EXIT
  python3 - "$CONFIG_PATH" "$ARM_OVERRIDE" "$RUN_CONFIG" <<'PY'
import json, sys
from pathlib import Path
from src.contracts import ARM_EXPECTED_MODEL, validate_arm_model_pairing

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
arm = sys.argv[2]
if arm not in ARM_EXPECTED_MODEL:
    raise SystemExit(f"Unsupported experiment key {arm!r}. Valid keys: {sorted(ARM_EXPECTED_MODEL)}")
cfg["arm"] = arm
cfg["clm_model_id"] = ARM_EXPECTED_MODEL[arm]
validate_arm_model_pairing(cfg)
Path(sys.argv[3]).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
PY
fi

python3 scripts/bootstrap_env.py --config "$RUN_CONFIG"
VENV_PY="$(python3 -c 'import json, os, sys; print(os.path.expanduser(json.load(open(sys.argv[1]))["venv_dir"]) + "/bin/python")' "$RUN_CONFIG")"

"$VENV_PY" -u -m src.download_models --config "$RUN_CONFIG"
"$VENV_PY" -u -m src.run_experiment --config "$RUN_CONFIG"
