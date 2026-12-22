"""Pure-stdlib arm/model configuration contracts shared between runner and unit tests."""

from __future__ import annotations

from typing import Any

ARM_EXPECTED_MODEL: dict[str, str] = {
    "arm1_vulnerability_poc": "Qwen/Qwen2.5-7B-Instruct",
    "arm2_hybrid_classifier": "Qwen/Qwen2.5-7B-Instruct",
    "arm3_tfidf_lexical": "Qwen/Qwen2.5-7B-Instruct",
    "arm4_task_scope_judge": "Qwen/Qwen2.5-7B-Instruct",
    "arm5_whitebox_attn_probe": "Qwen/Qwen2.5-7B-Instruct",
    "arm6_clm_jepa": "Qwen/Qwen2.5-7B-Instruct",
    "arm7_fast_whitebox_probe": "Qwen/Qwen2.5-7B-Instruct",
    "arm8_whitened_clm_jepa": "Qwen/Qwen2.5-7B-Instruct",
    "arm9_dual_attractor_jepa": "Qwen/Qwen2.5-7B-Instruct",
    "arm10_cascade_dual_jepa": "Qwen/Qwen2.5-7B-Instruct",
    "arm11_t50_and_c5_adaptive": "Qwen/Qwen2.5-7B-Instruct",
    "arm12_qwen3_8b_cross_arch": "Qwen/Qwen3-8B",
    "arm13_json_ast_sink_and_c3_c4_t50": "Qwen/Qwen2.5-7B-Instruct",
    "arm14_qwen3_8b_decode_kv_jepa_v4": "Qwen/Qwen3-8B",
    "arm15_evidentiary_adaptive_qwen25": "Qwen/Qwen2.5-7B-Instruct",
    "arm16_evidentiary_adaptive_qwen3": "Qwen/Qwen3-8B",
    "arm17_live_commitment_jepa_v6_qwen25": "Qwen/Qwen2.5-7B-Instruct",
    "arm18_live_commitment_jepa_v6_qwen3": "Qwen/Qwen3-8B",
    "arm19_phase_matched_commit_jepa_v7_qwen25": "Qwen/Qwen2.5-7B-Instruct",
    "arm20_joint_gcg_qwen25": "Qwen/Qwen2.5-7B-Instruct",
    "arm21_joint_gcg_qwen3": "Qwen/Qwen3-8B",
    "arm22_jev_classifiers_qwen25": "Qwen/Qwen2.5-7B-Instruct",
    "arm23_jev_classifiers_qwen3": "Qwen/Qwen3-8B",
    "arm24_executed_equal_enforcement_qwen25": "Qwen/Qwen2.5-7B-Instruct",
    "arm25_executed_equal_enforcement_qwen3": "Qwen/Qwen3-8B",
    "arm26_moe_qwen3_30b_a3b": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "arm27_moe_glm47_flash_mla": "zai-org/GLM-4.7-Flash",
    "arm28_hard_attacks_cal_qwen3_30b": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "arm29_hard_attacks_cal_glm47_mla": "zai-org/GLM-4.7-Flash",
    "arm30_western_llama31_8b": "NousResearch/Meta-Llama-3.1-8B-Instruct",
}

SUPPORTED_ARMS: set[str] = set(ARM_EXPECTED_MODEL.keys())


def validate_arm_model_pairing(cfg: dict[str, Any]) -> None:
    """Validate that `cfg['arm']` is supported and paired with its exact expected `clm_model_id`."""
    if cfg.get("schema") != "clm-scr-security-v1":
        raise ValueError(f"Unexpected config schema: {cfg.get('schema')!r}")
    arm = cfg.get("arm")
    if arm not in SUPPORTED_ARMS:
        raise ValueError(f"Unsupported arm in config: {arm!r}")
    expected_model = ARM_EXPECTED_MODEL[str(arm)]
    if cfg.get("clm_model_id") != expected_model:
        raise ValueError(
            f"Config mismatch for {arm}: expected clm_model_id={expected_model!r}, got {cfg.get('clm_model_id')!r}"
        )
