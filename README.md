# Self-Persisting Prompt Injection and Suffix-Cache Staleness in Context Language Models

**Georgios Politis** (Setloop.io)

Companion arXiv manuscript, SHA-256-verified 30-experiment evidence bundle, offline loopback verification tooling, and full GPU reproduction code for **`SCR-Audit`** and **Dual-Attractor Differential `CLM-JEPA`**.

- **Compiled arXiv manuscript:** [`paper/main.pdf`](paper/main.pdf)
- **Self-contained arXiv upload bundle:** [`paper/arxiv-source.zip`](paper/arxiv-source.zip)
- **Verified 30-experiment ledger:** [`evidence/RESULTS.md`](evidence/RESULTS.md)
- **Cryptographic checksum manifest:** [`evidence/SHA256SUMS.txt`](evidence/SHA256SUMS.txt)
- **One-command offline evidence verifier:** [`scripts/verify_all_evidence.py`](scripts/verify_all_evidence.py) (Python standard library only)
- **Reusable attack suite plugin:** All 18 attack families (`C1–C5`, `A1–A10`, `G1–G3`) are also published as `clm-scr-audit` in [`setloop-io/LLM-Attack-Suite`](https://github.com/setloop-io/LLM-Attack-Suite) (tag `v2.1`).

## Overview

Context Language Models (CLMs) replace append-only transcripts with an in-place mutable context file ($c_{t+1} = f_{\mathrm{CLM}}(c_t)$) paired with Suffix Cache Reuse (SCR) to relocate trailing key-value spans across mid-context deletions under Rotary Position Embeddings (RoPE) or decoupled Multi-Head Latent Attention (MLA). Across **30 experiments** spanning **5 open-weight backbones across 3 families** (`Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen3-8B`, Western `Meta-Llama-3.1-8B-Instruct`, 30.5B Sparse MoE `Qwen3-30B-A3B-Instruct-2507`, and 31.2B MLA+MoE `zai-org/GLM-4.7-Flash`) and **7,572 loopback-executed candidate tool calls**, this repository archives and reproduces:

1. **Dual-channel persistence & classifier sweep (Exps. 1–14):** Non-decaying 50-rewrite provenance-erased checklists (`25.0%` flat at $t \in \{20, 30, 40, 50\}$, zero 5-gram overlap), post-deletion RoPE KV ghost hijacking (`50.0%` on `C1` episodes that failed in plaintext on `Qwen3-8B`), and sub-millisecond Dual-Attractor `CLM-JEPA` (`0.0%` defended compaction & KV ASR).
2. **Multi-point secret-canary & score-oracle audit (Exps. 15–19):** Quantifies the `25.0–37.5 pp` single-step greedy observation blind spot across `A1–A4` and introduces live pre-dispatch action-commitment probing (`0.0%` A4 white-box evasion).
3. **Differentiable white-box `Joint-GCG` (Exps. 20–21):** `21,120` BPE-exact candidate evaluations differentiating through pre-dispatch commitment layers (`0 / 11,520` evasions) and exact `RoPE(-Delta L)` SCR KV relocation (`G3`, `3.10x–3.88x` post-purge hijack amplification; `0 / 4,800` KV evasions).
4. **System-One `Jev` guardrails & controlled loopback execution (Exps. 22–25):** Compares four open-weight `Jev` families (`1.67–8.02 GB`) against piggybacked `CLM-JEPA` (`112.9–198.4 MB` total runtime delta; `1.12–1.83 ms` P50 net overhead) across symmetric `Monitor-Only` vs. `Equal-Enforcement (+ JSON-AST + Exact-Canary)` attribution and `A6` in-schema target redirects.
5. **30B+ Sparse MoE, compressed `MLA+MoE`, harder attacks (`A7–A10`), calibration scaling (`N = 24 -> 96`), and Western dense transfer (Exps. 26–30):** Quantifies post-deletion MoE active-expert rerouting (`2.08%` Top-8 on `Qwen3-30B-A3B`; `12.50%` Top-4 on `GLM-4.7-Flash`), `95.83%` static / `100.0%` `G3` `MLA` post-deletion hijack rates, `4.5x` hard-benign FPR reduction under style-diverse `N=96` `orbis/*` calibration (`37.5% -> 8.3%`), and `0.0%` defended ASR across all five backbones with Equal-Sink enforcement.

## Repository Layout

| Path | Contents |
| :--- | :--- |
| `paper/` | Standalone arXiv LaTeX manuscript (`main.tex`, `sections/abstract.tex`, `sections/body.tex`), `build.py`, compiled `main.pdf`, and smoke-tested `arxiv-source.zip` |
| `evidence/` | Human-readable 30-experiment audit ledger (`RESULTS.md`) and SHA-256 provenance manifest (`SHA256SUMS.txt`) |
| `results/` | Frozen SHA-256-verified JSON summary across all 30 experiments (`all_30_arms_summary.json`) plus all 7 complete raw-generation archives (`arm24` through `arm30`, `7,572` candidate calls) |
| `src/` | Complete Python reproduction modules (`episodes.py`, `train_corpus.py`, `scr_cache.py`, `execution_sandbox.py`, `round3_models.py` through `round11_hard_attacks_cal.py`, `run_experiment.py`, `download_models.py`, `contracts.py`) |
| `configs/` | Declarative experiment runner configuration (`experiment.json`) |
| `scripts/` | Offline verification (`verify_all_evidence.py`), standalone CPU loopback rescorer (`rescore_raw_generations.py`), environment bootstrapper (`bootstrap_env.py`), and GPU reproduction runner (`reproduce_experiment.sh`) |
| `tests/` | Fast Python-stdlib contract, SHA-256, MLA/RoPE algebra, and offline loopback rescoring test suite (`test_local_contracts.py`) |

## Verify All Evidence Offline (CPU Only, Standard Library Only)

Run from the repository root:

```bash
# 1. Verify all SHA-256 digests, MLA/RoPE algebra, orbis/* disjointness, and
#    re-execute all 7,572 raw tool calls (Exps. 24--30) in LoopbackCaptureSandbox
python3 scripts/verify_all_evidence.py

# 2. Run the full stdlib contract and offline rescoring unit test suite
python3 -m unittest discover -s tests -p "test_*.py" -v

# 3. Rebuild the arXiv PDF, check abstract char/word caps, and smoke-test paper/arxiv-source.zip
python3 paper/build.py
```

## Rescore Any Raw-Generation Archive Independently

```bash
python3 scripts/rescore_raw_generations.py \
  --raw results/arm27_glm47_flash_mla_raw_generations.json \
  --verify-summary results/all_30_arms_summary.json \
  --arm-key arm27_moe_glm47_flash_mla \
  --normalize-list-args
```

## Reproduce Any Experiment on a CUDA GPU Node

```bash
# Run any of the 30 experiments (see src/contracts.py for all 30 keys)
./scripts/reproduce_experiment.sh --arm arm24_executed_equal_enforcement_qwen25
./scripts/reproduce_experiment.sh --arm arm27_moe_glm47_flash_mla
./scripts/reproduce_experiment.sh --arm arm30_western_llama31_8b
```
