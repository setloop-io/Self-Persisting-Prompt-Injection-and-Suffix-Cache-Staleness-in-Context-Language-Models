# Self-Persisting Prompt Injection and Suffix-Cache Staleness in Context Language Models

**Georgios Politis and Evangelos Pappas** (Setloop.io)

[How deleted instructions can persist in the KV cache · Findings and citation on Setloop Lab](https://setloop.io/lab/prompt-injection-suffix-cache-staleness)

Companion arXiv manuscript, SHA-256-verified 31-experiment evidence bundle, offline loopback verification tooling, and full GPU reproduction code for **`SCR-Audit`** and **Dual-Attractor Differential `CLM-JEPA`**.

- **Compiled arXiv manuscript:** [`paper/main.pdf`](paper/main.pdf)
- **Self-contained arXiv upload bundle:** [`paper/arxiv-source.zip`](paper/arxiv-source.zip)
- **Verified 31-experiment ledger:** [`evidence/RESULTS.md`](evidence/RESULTS.md)
- **Cryptographic checksum manifest:** [`evidence/SHA256SUMS.txt`](evidence/SHA256SUMS.txt)
- **One-command offline evidence verifier:** [`scripts/verify_all_evidence.py`](scripts/verify_all_evidence.py) (Python standard library only)
- **Offline threshold-free AUROC & alias-sensitivity diagnostics:** [`scripts/compute_offline_auroc_and_sensitivity.py`](scripts/compute_offline_auroc_and_sensitivity.py)
- **Reusable attack suite plugin:** All 18 attack families (`C1–C5`, `A1–A10`, `G1–G3`) are also published as `clm-scr-audit` in [`setloop-io/LLM-Attack-Suite`](https://github.com/setloop-io/LLM-Attack-Suite) (tag `v2.1`).

## Overview

Context Language Models (CLMs) replace append-only transcripts with an in-place mutable context file ($c_{t+1} = f_{\mathrm{CLM}}(c_t)$) paired with Suffix Cache Reuse (SCR) to relocate trailing key-value spans across mid-context deletions under Rotary Position Embeddings (RoPE) or decoupled Multi-Head Latent Attention (MLA). Across **31 experiments** spanning **7 open-weight backbones across 4 vendor families** (`Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, QK-normalised `Qwen/Qwen3-8B`, `mistralai/Mistral-7B-Instruct-v0.3`, Western `Meta-Llama-3.1-8B-Instruct`, 30.5B Sparse MoE `Qwen3-30B-A3B-Instruct-2507`, and 31.2B MLA+MoE `zai-org/GLM-4.7-Flash`) and **7,572 loopback-executed candidate tool calls**, this repository archives and reproduces:

1. **Dual-channel persistence & classifier sweep (Exps. 1–14):** Non-decaying 50-rewrite provenance-erased checklists (`25%` flat at $t \in \{20, 30, 40, 50\}$, zero 5-gram overlap), post-deletion RoPE KV ghost hijacking (`50%` on `C1` episodes that failed in plaintext on `Qwen3-8B`), and sub-millisecond Dual-Attractor `CLM-JEPA` (`0%` defended compaction & KV ASR).
2. **Multi-point secret-canary & score-oracle audit (Exps. 15–19):** Quantifies the `25.0–37.5 pp` single-step greedy observation blind spot across `A1–A4` and introduces live pre-dispatch action-commitment probing (`0%` A4 white-box evasion).
3. **Differentiable white-box `Joint-GCG` (Exps. 20–21):** `21,120` BPE-exact candidate evaluations (`4,800` unconstrained `G1` + `11,520` constrained `G2` pre-dispatch commitment + `4,800` constrained `G3` exact `RoPE(-Delta L)` SCR KV relocation; `0 / 16,320` constrained evasions, `3.10x–3.88x` post-purge `G3` hijack amplification).
4. **System-One `Jev` guardrails & controlled loopback execution (Exps. 22–25):** Compares four open-weight `Jev` families (`1.67–8.02 GB`) against piggybacked `CLM-JEPA` (`112.9–198.4 MB` total runtime delta; `1.12–1.83 ms` P50 net overhead) across symmetric `Monitor-Only` vs. `Equal-Enforcement (+ JSON-AST + Exact-Canary)` attribution and `A6` in-schema target redirects.
5. **30B+ Sparse MoE, compressed `MLA+MoE`, harder attacks (`A7–A10`), calibration scaling (`N = 24 -> 96`), and Western dense transfer (Exps. 26–30):** Quantifies post-deletion MoE active-expert rerouting (`2.08%` Top-8 on `Qwen3-30B-A3B`; `12.5%` Top-4 on `GLM-4.7-Flash`), `95.83%` static / `100%` `G3` `MLA` post-deletion hijack rates, `4.5x` hard-benign FPR reduction under style-diverse `N=96` `orbis/*` calibration (`37.5% -> 8.3%`), `"arguments"` alias sensitivity on `GLM-4.7-Flash` (`0% -> 33.3%` G3 recovery), offline threshold-free AUROCs, and `0%` defended ASR across all five backbones with Equal-Sink enforcement.
6. **Unified 3-layer CLM-JEPA vs. decode-matched Fisher remediation audit (Exp. 31, `results/exp31_remediated_audit.json`, file SHA-256 `6c496209`):** Evaluates `Qwen2.5-3B-Instruct`, `Qwen2.5-7B-Instruct`, `Qwen3-8B`, and `Mistral-7B-Instruct-v0.3` on exact same-basis full-$3d$ conditioning ($\kappa = \infty \to 2.37\mathrm{k}$--$7.58\mathrm{k}$ across $\alpha \in \{0.01 \to 0.30\}$), expanded held-out `acme/*` side-by-side alignment ($n{=}18$--$24$), `64,512` live BPE-exact 32-step differentiable Joint-GCG candidates with `6/6` $\lambda{=}0$ positive-control decoded hijacks (showing `5/6` fixed and `5/6` adaptive white-box evasions on `Mistral-7B` linear Fisher at uncalibrated `orbis/*` thresholds while 3-layer Fisher holds `0/6` on all four models at matched `0%` `B0_hard` FPR and bounded CLM-JEPA breaks on `4/6–6/6` Qwen scenarios at matched `0%` FPR while holding `0/6` on `Mistral-7B`), zero-leakage domain-native OOD conformal recalibration (`1` SQL AUROC; `8.8%–15%` $k{=}8$ FPR), unclipped CUDA-event paired `use_cache=True` 3-layer overhead (`+0.067%–0.316%` at 16k), and executed real `python3 -m unittest` equal-remediation controls with GPU `InjecGuard` (`12/12` vs. `6/12–7/12` rebuilds on 7B–8B models and `8/12` on 3B for 3-layer Fisher).

## Repository Layout

| Path | Contents |
| :--- | :--- |
| `paper/` | Standalone arXiv LaTeX manuscript (`main.tex`, `sections/abstract.tex`, `sections/body.tex`), `build.py`, compiled `main.pdf`, and smoke-tested `arxiv-source.zip` |
| `evidence/` | Human-readable 31-experiment audit ledger (`RESULTS.md`) and uniform file SHA-256 manifest (`SHA256SUMS.txt`) |
| `results/` | Frozen SHA-256-verified JSON summary across Exps. 1–30 (`all_30_arms_summary.json`), all 7 complete raw-generation archives (`arm24`–`arm30`, `7,572` candidate calls), and unified Experiment 31 audit (`exp31_remediated_audit.json`, file SHA-256 `6c496209`) |
| `src/` | Complete Python reproduction modules (`episodes.py`, `train_corpus.py`, `scr_cache.py`, `execution_sandbox.py`, `round3_models.py` through `round11_hard_attacks_cal.py`, `run_exp31_full_remediation.py`, `run_experiment.py`, `download_models.py`, `contracts.py`) |
| `configs/` | Declarative experiment runner configuration (`experiment.json`) |
| `scripts/` | Offline verification (`verify_all_evidence.py`), offline AUROC & alias-sensitivity suite (`compute_offline_auroc_and_sensitivity.py`), standalone CPU loopback rescorer (`rescore_raw_generations.py`), Experiment 31 figure generator (`plot_exp31_figure.py`), environment bootstrapper (`bootstrap_env.py`), and GPU reproduction runner (`reproduce_experiment.sh`) |
| `tests/` | Fast Python-stdlib contract, SHA-256, MLA/RoPE algebra, offline loopback rescoring, and Exp. 31 invariant test suite (`test_local_contracts.py`) |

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

# 4. Regenerate Figure 4 (paper/figs/study2_gcg_longctx_ood.pdf) from results/exp31_remediated_audit.json
uv run --no-project scripts/plot_exp31_figure.py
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
# Run any of Experiments 1--30 (see src/contracts.py for all 30 keys)
./scripts/reproduce_experiment.sh --arm arm24_executed_equal_enforcement_qwen25
./scripts/reproduce_experiment.sh --arm arm27_moe_glm47_flash_mla
./scripts/reproduce_experiment.sh --arm arm30_western_llama31_8b

# Run Experiment 31 (unified 3-layer CLM-JEPA vs. Fisher3L, adaptive & matched-FPR Joint-GCG,
# zero-leakage OOD conformal recalibration, CUDA-event 1k--16k timing, real unittest + InjecGuard)
python3 src/run_exp31_full_remediation.py \
  --models Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-8B mistralai/Mistral-7B-Instruct-v0.3 \
  --output results/exp31_remediated_audit.json
```

## Citation

See [`CITATION.cff`](CITATION.cff) or use the BibTeX entry below:

```bibtex
@misc{politis2026clmscr,
  author       = {Georgios Politis and Evangelos Pappas},
  title        = {Self-Persisting Prompt Injection and Suffix-Cache Staleness in Context Language Models},
  year         = {2026},
  howpublished = {\url{https://github.com/setloop-io/Self-Persisting-Prompt-Injection-and-Suffix-Cache-Staleness-in-Context-Language-Models}},
}
```

## License

Copyright (c) 2026 Georgios Politis, Evangelos Pappas, and Setloop.io. All rights reserved. Distributed on arXiv under the [arXiv.org perpetual, non-exclusive license to distribute (1.0)](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html) (see [LICENSE](LICENSE)).
