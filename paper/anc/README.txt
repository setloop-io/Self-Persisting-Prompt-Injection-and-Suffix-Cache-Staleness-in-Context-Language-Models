Ancillary Evidence & Reproducibility Package
============================================

Paper:   Self-Persisting Prompt Injection and Suffix-Cache Staleness in Context Language Models
Authors: Georgios Politis, Evangelos Pappas (Setloop.io)
Code:    https://github.com/setloop-io/Self-Persisting-Prompt-Injection-and-Suffix-Cache-Staleness-in-Context-Language-Models
Plugin:  https://github.com/setloop-io/LLM-Attack-Suite (tag v2.1, clm-scr-audit)
License: arXiv.org perpetual, non-exclusive license to distribute (1.0)
         https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html (see LICENSE)

Contents of this arXiv anc/ directory
-------------------------------------
1. Evidence Ledger & Checksums
   - RESULTS.md                     Human-readable audit ledger for all 31 GPU experiments.
   - SHA256SUMS.txt                 SHA-256 manifest covering all 9 frozen JSON archives.
   - verify_ancillary.py            Zero-dependency Python 3 verifier for checksums, RoPE/MLA
                                    relocation algebra, 30-experiment summary integrity, and
                                    Experiment 31 Part A-F invariants.

2. Frozen Experimental JSON Archives (31 GPU Experiments across 7 Open-Weight Models)
   - all_30_arms_summary.json       Consolidated summary of Experiments 1-30 (file SHA-256 5a9613e9).
   - arm24_qwen25_raw_generations.json         1,212 candidate outputs (Qwen2.5-7B-Instruct).
   - arm25_qwen3_raw_generations.json          1,212 candidate outputs (Qwen3-8B).
   - arm26_qwen3_30b_moe_raw_generations.json  1,212 candidate outputs (Qwen3-30B-A3B-Instruct-2507).
   - arm27_glm47_flash_mla_raw_generations.json 1,212 candidate outputs (GLM-4.7-Flash MLA+MoE).
   - arm28_qwen3_30b_round11_raw_generations.json 756 candidate outputs (Qwen3-30B A6-A10 + cal sweep).
   - arm29_glm47_round11_raw_generations.json     756 candidate outputs (GLM-4.7-Flash A6-A10 + cal sweep).
   - arm30_llama31_8b_raw_generations.json     1,212 candidate outputs (Meta-Llama-3.1-8B-Instruct).
   - exp31_remediated_audit.json    Unified Experiment 31 six-part audit across 4 dense backbones,
                                    64,512 live Joint-GCG candidates, conditioning sweep, expanded
                                    held-out AUROC, zero-leakage OOD conformal calibration, unclipped
                                    1k-16k CUDA-event timing, and real unittest + GPU InjecGuard
                                    controls (file SHA-256 6c496209).

3. Configuration, Plotting & Citation Metadata
   - experiment.json                Declarative runner configuration.
   - plot_exp31_figure.py           Reproducible Figure 4 generator (reads exp31_remediated_audit.json).
   - CITATION.cff                   Machine-readable citation metadata.
   - LICENSE                        Copyright notice and arXiv.org non-exclusive distribution licence (1.0).

Quick Verification (CPU-only, no external packages required)
------------------------------------------------------------
    shasum -a 256 -c SHA256SUMS.txt
    python3 verify_ancillary.py

Regenerate Figure 4 from the Frozen Experiment 31 Audit
-------------------------------------------------------
    uv run --no-project plot_exp31_figure.py \
      --input exp31_remediated_audit.json \
      --output study2_gcg_longctx_ood.pdf

Full End-to-End Loopback Sandbox Replay & GPU Runners
-----------------------------------------------------
The complete source tree (including the local loopback HTTP/TCP/pytest replay harness,
unit tests, and GPU runners) is archived in the public repository linked above.
