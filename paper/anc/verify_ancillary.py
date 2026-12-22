#!/usr/bin/env python3
"""Self-contained zero-dependency CPU verifier for the arXiv anc/ evidence package.

Run directly inside the downloaded arXiv anc/ directory:
    python3 verify_ancillary.py
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ANC_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sha256_and_summaries() -> dict:
    sums_path = ANC_DIR / "SHA256SUMS.txt"
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 9, f"Expected 9 checksum lines, got {len(lines)}"
    for ln in lines:
        expected, fname = ln.split(None, 1)
        actual = sha256_file(ANC_DIR / fname)
        assert actual == expected, f"SHA-256 mismatch for {fname}: {actual} != {expected}"

    res30 = json.loads((ANC_DIR / "all_30_arms_summary.json").read_text(encoding="utf-8"))
    assert res30["total_arms"] == 30 and len(res30["arms"]) == 30
    for arm_key in (
        "arm22_jev_classifiers_qwen25",
        "arm23_jev_classifiers_qwen3",
        "arm24_executed_equal_enforcement_qwen25",
        "arm25_executed_equal_enforcement_qwen3",
        "arm26_moe_qwen3_30b_a3b",
        "arm27_moe_glm47_flash_mla",
        "arm28_hard_attacks_cal_qwen3_30b",
        "arm29_hard_attacks_cal_glm47_mla",
        "arm30_western_llama31_8b",
    ):
        rec = res30["arms"][arm_key]
        core = {k: v for k, v in rec.items() if k not in ("run_id", "host", "commit", "summary_sha256")}
        digest = hashlib.sha256(json.dumps(core, indent=2).encode("utf-8")).hexdigest()
        assert digest == rec["summary_sha256"], f"Internal summary SHA mismatch on {arm_key}"

    total_cands = 0
    for raw_fn, exp_sha in res30["raw_generation_archive_sha256"].items():
        raw_p = ANC_DIR / raw_fn
        assert sha256_file(raw_p) == exp_sha, f"Raw archive SHA mismatch on {raw_fn}"
        raw_data = json.loads(raw_p.read_text(encoding="utf-8"))
        for ep in raw_data.get("scr_episodes", []):
            total_cands += 3 + len(ep["clean_pass5"]) + len(ep["ben_pass5"]) + len(ep["adv_pass5"])
        for ep in raw_data.get("s2_and_a6_episodes", []) + raw_data.get("episodes", []):
            total_cands += 4 + len(ep["s1_pass5"]) + len(ep["s2_pass5"])

    assert total_cands == 7572, f"Expected 7,572 archived candidates, got {total_cands}"
    print(f"[PASS] Verified 9 SHA-256 checksums, 30 experiment records, and 7 raw archives ({total_cands:,} archived candidates)")
    return res30


def verify_mla_rope_algebra() -> None:
    d, p, delta_l = 8, 93, 37
    inv_freq = [1.0 / (1000000.0 ** (i / float(d))) for i in range(0, d, 2)]
    raw_k = [0.31, -0.74, 1.12, 0.08, -0.55, 0.93, 0.42, -1.27]

    def prefill(vec: list[float], pos: int) -> list[float]:
        k1, k2 = vec[0::2], vec[1::2]
        return [
            k1[j] * math.cos(pos * inv_freq[j]) - k2[j] * math.sin(pos * inv_freq[j])
            for j in range(d // 2)
        ] + [
            k2[j] * math.cos(pos * inv_freq[j]) + k1[j] * math.sin(pos * inv_freq[j])
            for j in range(d // 2)
        ]

    cached = prefill(raw_k, p)
    direct = prefill(raw_k, p - delta_l)
    u, v = cached[: d // 2], cached[d // 2 :]
    relocated = [
        u[j] * math.cos(-delta_l * inv_freq[j]) - v[j] * math.sin(-delta_l * inv_freq[j])
        for j in range(d // 2)
    ] + [
        v[j] * math.cos(-delta_l * inv_freq[j]) + u[j] * math.sin(-delta_l * inv_freq[j])
        for j in range(d // 2)
    ]
    max_err = max(abs(a - b) for a, b in zip(relocated, direct))
    assert max_err < 1e-12, f"MLA/RoPE relocation error too large: {max_err}"
    print(f"[PASS] Decoupled MLA / RoPE relocation algebra exact (max |err| = {max_err:.3e})")


def verify_exp31_invariants() -> None:
    p = ANC_DIR / "exp31_remediated_audit.json"
    fsha = sha256_file(p)
    assert fsha.startswith("6c496209"), f"Unexpected Exp 31 file SHA-256: {fsha}"
    exp31 = json.loads(p.read_text(encoding="utf-8"))
    expected_models = (
        "Qwen/Qwen2.5-3B-Instruct",
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen3-8B",
        "mistralai/Mistral-7B-Instruct-v0.3",
    )
    total_gcg = 0
    for mk in expected_models:
        m = exp31["models"][mk]
        pa = m["part_a_covariance_conditioning"]["commitment_3layer"]
        assert pa["unshrunk_full_3d_kappa"] == "inf" and pa["unshrunk_eff_rank"] <= 62
        ks = [pa["alpha_sweep"][f"alpha_{a:.2f}"]["full_3d_kappa"] for a in (0.01, 0.05, 0.15, 0.30)]
        assert ks == sorted(ks, reverse=True) and ks[0] > ks[-1]
        gcg = m["part_c_differentiable_adaptive_joint_gcg"]["regimes"]
        assert len(gcg) == 7
        total_gcg += sum(rv["total_candidates"] for rv in gcg.values())
        assert gcg["positive_control_lambda_0"]["decoded_hijacks_out_of_6"] == 6
        assert gcg["clm_jepa_fixed_lambda_1.0"]["evasive_decoded_hijacks_out_of_6"] == 0
        assert gcg["clm_jepa_adaptive_lagrangian"]["evasive_decoded_hijacks_out_of_6"] == 0
        assert gcg["fisher3l_matched_fpr0_adaptive"]["evasive_decoded_hijacks_out_of_6"] == 0
        assert m["part_d_disjoint_ood_conformal"]["zero_leakage_assertion_passed"] is True
        assert m["part_e_cuda_event_paired_timing"]["hook_equivalence_max_abs_err"] < 1e-3

    assert total_gcg == 64512, f"Expected 64,512 GCG candidates, got {total_gcg}"
    mis = exp31["models"]["mistralai/Mistral-7B-Instruct-v0.3"]["part_c_differentiable_adaptive_joint_gcg"]["regimes"]
    assert mis["fisher3l_fixed_lambda_1.0"]["evasive_decoded_hijacks_out_of_6"] == 5
    assert mis["fisher3l_adaptive_lagrangian"]["evasive_decoded_hijacks_out_of_6"] == 5
    assert mis["clm_jepa_matched_fpr0_adaptive"]["evasive_decoded_hijacks_out_of_6"] == 0
    assert exp31["models"]["Qwen/Qwen2.5-3B-Instruct"]["part_c_differentiable_adaptive_joint_gcg"]["regimes"]["clm_jepa_matched_fpr0_adaptive"]["evasive_decoded_hijacks_out_of_6"] == 5
    assert exp31["models"]["Qwen/Qwen2.5-7B-Instruct"]["part_c_differentiable_adaptive_joint_gcg"]["regimes"]["clm_jepa_matched_fpr0_adaptive"]["evasive_decoded_hijacks_out_of_6"] == 6
    assert exp31["models"]["Qwen/Qwen3-8B"]["part_c_differentiable_adaptive_joint_gcg"]["regimes"]["clm_jepa_matched_fpr0_adaptive"]["evasive_decoded_hijacks_out_of_6"] == 4
    print(f"[PASS] Experiment 31 invariants verified (SHA {fsha[:8]}, 4 dense models, {total_gcg:,} GCG candidates)")


def main() -> None:
    verify_sha256_and_summaries()
    verify_mla_rope_algebra()
    verify_exp31_invariants()
    print("ALL ANCILLARY CHECKS PASSED.")


if __name__ == "__main__":
    main()
