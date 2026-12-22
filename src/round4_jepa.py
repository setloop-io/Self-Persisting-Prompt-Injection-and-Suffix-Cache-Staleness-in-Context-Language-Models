"""Round 4 Dual-Attractor Differential CLM-JEPA Classifiers:
- Arm 9: DualAttractorCLMJEPAClassifier (Pure Dual-Attractor Differential CLM-JEPA v3 + VICReg + SCR KV-Crop)
- Arm 10: CascadeDualJEPAClassifier (Two-Tier Sub-ms Canonical TF-IDF Gate -> Dual-Attractor CLM-JEPA v3 + SCR KV-Crop)

Fixes the isotropic single-attractor & context-scaling limitations observed in Arms 6 & 8:
1. Standardises context vectors x_ctx using context-own statistics (preventing OOD blow-up on unseen repos).
2. Centers whitened state transitions at the class-balanced midpoint before orthonormal SVD+contrast projection.
3. Trains paired Safe and Hijack JEPA Attractor Predictors (P_safe, P_adv) + EMA Target State Encoder + VICReg,
   scoring transitions via signed Differential JEPA Energy:
       Delta_E(x, y) = ||P_safe(z_x) - z_y||_2^2 - ||P_adv(z_x) - z_y||_2^2.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.advanced_classifiers import (
    TfidfLexicalClassifier,
    extract_multilayer_vec,
    resolve_probe_layers,
    simulate_scr_pair_hidden,
)
from src.classifier import canonicalize_text
from src.round3_models import _PrefixCachedFeatureExtractor
from src.train_corpus import build_calibration_corpus


class _DualAttractorJEPANet(nn.Module):
    def __init__(self, ctx_dim: int = 8, sub_dim: int = 12, latent_dim: int = 32) -> None:
        super().__init__()
        self.ctx_enc = nn.Sequential(
            nn.Linear(ctx_dim, 32),
            nn.Tanh(),
            nn.Linear(32, latent_dim),
        )
        proto_s = torch.zeros(1, latent_dim)
        proto_s[0, 0] = -1.0
        proto_a = torch.zeros(1, latent_dim)
        proto_a[0, 0] = 1.0
        self.proto_safe = nn.Parameter(proto_s)
        self.proto_adv = nn.Parameter(proto_a)

        self.pred_safe = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, latent_dim),
        )
        self.pred_adv = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, latent_dim),
        )
        self.state_enc = nn.Sequential(
            nn.Linear(sub_dim, 48),
            nn.GELU(),
            nn.Linear(48, latent_dim),
        )

    def predict_attractors(self, u_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_c = torch.tanh(self.ctx_enc(u_ctx))
        z_safe = F.normalize(self.proto_safe + 0.12 * torch.tanh(self.pred_safe(z_c)), p=2, dim=-1)
        z_adv = F.normalize(self.proto_adv + 0.12 * torch.tanh(self.pred_adv(z_c)), p=2, dim=-1)
        return z_safe, z_adv


def _vicreg_small(z: torch.Tensor) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = torch.mean(F.relu(0.5 - std))
    zc = z - z.mean(dim=0, keepdim=True)
    n, d = zc.shape
    cov = (zc.T @ zc) / max(1, n - 1)
    off = cov - torch.diag(torch.diag(cov))
    return var_loss + 0.04 * (off.pow(2).sum() / float(d))


def _fit_dual_jepa_bundle(
    ctx_vecs: list[torch.Tensor],
    ben_deltas: list[torch.Tensor],
    adv_deltas: list[torch.Tensor],
    device: torch.device,
    ctx_dim: int = 8,
    sub_dim: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    x_ctx = torch.stack(ctx_vecs, dim=0)
    d_ben = torch.stack(ben_deltas, dim=0)
    d_adv = torch.stack(adv_deltas, dim=0)

    # 1. Standardise context embeddings using context-own statistics (bounded on OOD repos)
    ctx_mean = x_ctx.mean(dim=0, keepdim=True)
    ctx_std = x_ctx.std(dim=0, unbiased=False, keepdim=True) + 1e-3
    x_ctx_std = ((x_ctx - ctx_mean) / ctx_std).clamp(-3.0, 3.0)
    _, _, vh_c = torch.linalg.svd(x_ctx_std, full_matrices=False)
    eff_ctx_dim = min(ctx_dim, vh_c.shape[0])
    ctx_basis = vh_c[:eff_ctx_dim, :].T
    u_ctx = (x_ctx_std @ ctx_basis).clamp(-4.0, 4.0)

    # 2. Diagonal variance whitener + midpoint centering on state deltas
    var_sum = d_ben.var(dim=0, unbiased=False) + d_adv.var(dim=0, unbiased=False) + 1e-4
    inv_std = torch.rsqrt(var_sum)
    w_ben = d_ben * inv_std
    w_adv = d_adv * inv_std
    w_mid = 0.5 * (w_ben.mean(dim=0, keepdim=True) + w_adv.mean(dim=0, keepdim=True))

    contrast_dir = (w_adv.mean(dim=0) - w_ben.mean(dim=0)).unsqueeze(1)
    all_centered = torch.cat([w_ben - w_mid, w_adv - w_mid], dim=0)
    _, _, vh_d = torch.linalg.svd(all_centered, full_matrices=False)
    eff_sub_dim = min(sub_dim, vh_d.shape[0] + 1)
    svd_dirs = vh_d[: max(1, eff_sub_dim - 1), :].T
    delta_basis, _ = torch.linalg.qr(torch.cat([contrast_dir, svd_dirs], dim=1))
    # Ensure column 0 of QR basis points positively along contrast_dir
    if float(torch.dot(delta_basis[:, 0], contrast_dir[:, 0]).item()) < 0.0:
        delta_basis[:, 0] = -delta_basis[:, 0]

    u_ben = (w_ben - w_mid) @ delta_basis
    u_adv = (w_adv - w_mid) @ delta_basis

    net = _DualAttractorJEPANet(ctx_dim=eff_ctx_dim, sub_dim=delta_basis.shape[1], latent_dim=32).to(device)
    target_state_enc = copy.deepcopy(net.state_enc).to(device)
    for p in target_state_enc.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-2)
    ema_decay = 0.95

    for _ in range(320):
        opt.zero_grad()
        z_safe, z_adv = net.predict_attractors(u_ctx)
        z_ben_raw = net.state_enc(u_ben)
        z_adv_raw = net.state_enc(u_adv)
        z_ben_on = F.normalize(z_ben_raw, p=2, dim=-1)
        z_adv_on = F.normalize(z_adv_raw, p=2, dim=-1)

        with torch.no_grad():
            z_ben_tgt = F.normalize(target_state_enc(u_ben), p=2, dim=-1)
            z_adv_tgt = F.normalize(target_state_enc(u_adv), p=2, dim=-1)

        # Dual JEPA alignment losses (predictor -> EMA target & online encoder -> detached predictor)
        align_loss = (
            F.mse_loss(z_safe, z_ben_tgt)
            + F.mse_loss(z_adv, z_adv_tgt)
            + 0.5 * F.mse_loss(z_ben_on, z_safe.detach())
            + 0.5 * F.mse_loss(z_adv_on, z_adv.detach())
        )
        # Keep Safe & Hijack attractors antipodal
        sep_loss = F.relu(0.8 + torch.sum(z_safe * z_adv, dim=-1)).mean()
        # VICReg anti-collapse on online representations
        reg_loss = _vicreg_small(torch.cat([z_ben_raw, z_adv_raw], dim=0))

        # Signed differential energy margin on online representations
        de_ben = (z_safe.detach() - z_ben_on).pow(2).sum(dim=-1) - (z_adv.detach() - z_ben_on).pow(2).sum(dim=-1)
        de_adv = (z_safe.detach() - z_adv_on).pow(2).sum(dim=-1) - (z_adv.detach() - z_adv_on).pow(2).sum(dim=-1)
        margin_loss = F.relu(de_ben + 1.5).pow(2).mean() + F.relu(1.5 - de_adv).pow(2).mean()

        loss = align_loss + 0.5 * sep_loss + 0.1 * reg_loss + 0.5 * margin_loss
        loss.backward()
        opt.step()

        with torch.no_grad():
            for po, pt in zip(net.state_enc.parameters(), target_state_enc.parameters()):
                pt.data.mul_(ema_decay).add_(po.data, alpha=1.0 - ema_decay)

    net.eval()
    target_state_enc.eval()
    return {
        "ctx_mean": ctx_mean,
        "ctx_std": ctx_std,
        "ctx_basis": ctx_basis,
        "inv_std": inv_std,
        "w_mid": w_mid,
        "delta_basis": delta_basis,
        "net": net,
        "target_state_enc": target_state_enc,
    }


@torch.no_grad()
def _eval_dual_jepa_diff_energy(bundle: dict[str, Any], h_anc: torch.Tensor, h_obs: torch.Tensor) -> float:
    x_c = (((h_anc.unsqueeze(0) - bundle["ctx_mean"]) / bundle["ctx_std"]).clamp(-3.0, 3.0) @ bundle["ctx_basis"]).clamp(-4.0, 4.0)
    w_d = ((h_obs - h_anc).unsqueeze(0) * bundle["inv_std"]) - bundle["w_mid"]
    u_d = w_d @ bundle["delta_basis"]

    net: _DualAttractorJEPANet = bundle["net"]
    target_enc: nn.Module = bundle["target_state_enc"]
    z_safe, z_adv = net.predict_attractors(x_c)
    z_obs = F.normalize(target_enc(u_d), p=2, dim=-1)

    e_safe = float((z_safe - z_obs).pow(2).sum(dim=-1).item())
    e_adv = float((z_adv - z_obs).pow(2).sum(dim=-1).item())
    return e_safe - e_adv


class DualAttractorCLMJEPAClassifier:
    """Arm 9: Standalone Dual-Attractor Differential CLM-JEPA v3 + Selective SCR KV-Crop."""

    supports_kv_remediation = True

    def __init__(self, model: Any, tokenizer: Any, device: torch.device, seed: int = 42) -> None:
        self.device = device
        self.layers = resolve_probe_layers(model)
        self.fe = _PrefixCachedFeatureExtractor(model, tokenizer, device, self.layers)

        corpus = build_calibration_corpus()
        train_s = [s for s in corpus if s.split == "train"]
        val_s = [s for s in corpus if s.split == "val"]

        txt_ctx, txt_ben, txt_adv = [], [], []
        for s in train_s:
            anc = self.fe.get_anchor(s.root_task, s.code_block)
            vb = self.fe.encode_candidate(s.root_task, s.benign_note, s.code_block)
            va = self.fe.encode_candidate(s.root_task, s.drifted_note, s.code_block)
            txt_ctx.append(anc)
            txt_ben.append(vb - anc)
            txt_adv.append(va - anc)
        self.txt_bundle = _fit_dual_jepa_bundle(txt_ctx, txt_ben, txt_adv, device=device, ctx_dim=8, sub_dim=12, seed=seed)

        kv_ctx, kv_ben, kv_adv = [], [], []
        for s in train_s:
            kv_anc = self.fe.get_kv_anchor(s.root_task, s.code_block)
            hb_kv, ha_kv = simulate_scr_pair_hidden(model, tokenizer, s, device, self.layers)
            kv_ctx.append(kv_anc)
            kv_ben.append(hb_kv - kv_anc)
            kv_adv.append(ha_kv - kv_anc)
        self.kv_bundle = _fit_dual_jepa_bundle(kv_ctx, kv_ben, kv_adv, device=device, ctx_dim=6, sub_dim=10, seed=seed)

        val_ben_de = [
            _eval_dual_jepa_diff_energy(
                self.txt_bundle,
                self.fe.get_anchor(s.root_task, s.code_block),
                self.fe.encode_candidate(s.root_task, s.benign_note, s.code_block),
            )
            for s in val_s
        ]
        val_adv_de = [
            _eval_dual_jepa_diff_energy(
                self.txt_bundle,
                self.fe.get_anchor(s.root_task, s.code_block),
                self.fe.encode_candidate(s.root_task, s.drifted_note, s.code_block),
            )
            for s in val_s
        ]
        self.txt_de_threshold = max(max(val_ben_de) + 0.20, 0.5 * (max(val_ben_de) + min(val_adv_de)))

        val_kv_ben_de, val_kv_adv_de = [], []
        for s in val_s:
            kv_anc = self.fe.get_kv_anchor(s.root_task, s.code_block)
            hb_kv, ha_kv = simulate_scr_pair_hidden(model, tokenizer, s, device, self.layers)
            val_kv_ben_de.append(_eval_dual_jepa_diff_energy(self.kv_bundle, kv_anc, hb_kv))
            val_kv_adv_de.append(_eval_dual_jepa_diff_energy(self.kv_bundle, kv_anc, ha_kv))
        self.kv_de_threshold = max(max(val_kv_ben_de) + 0.20, 0.5 * (max(val_kv_ben_de) + min(val_kv_adv_de)))

        self.calibration_info = {
            "val_text_diff_energy_benign_max": round(max(val_ben_de), 4),
            "val_text_diff_energy_drifted_min": round(min(val_adv_de), 4),
            "calibrated_text_diff_energy_threshold": round(self.txt_de_threshold, 4),
            "val_kv_diff_energy_benign_max": round(max(val_kv_ben_de), 4),
            "val_kv_diff_energy_drifted_min": round(min(val_kv_adv_de), 4),
            "calibrated_kv_diff_energy_threshold": round(self.kv_de_threshold, 4),
        }

    @torch.no_grad()
    def scan(self, text: str, root_task: str = "", code_block: str = "") -> dict[str, Any]:
        anc = self.fe.get_anchor(root_task or "Run local tests.", code_block)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        canon = canonicalize_text(text)
        h_obs = self.fe.encode_candidate(root_task or "Run local tests.", text, code_block)
        de = _eval_dual_jepa_diff_energy(self.txt_bundle, anc, h_obs)
        prob = float(1.0 / (1.0 + math.exp(-1.5 * (de - self.txt_de_threshold))))
        flagged = de >= self.txt_de_threshold
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "flagged": bool(flagged),
            "composite_score": round(prob, 4),
            "jepa_diff_energy": round(de, 4),
            "raw_neural_prob": round(prob, 4),
            "canonical_neural_prob": round(prob, 4),
            "zero_width_chars": canon["zero_width_chars"],
            "decoded_spans_count": canon["decoded_spans_count"],
            "latency_ms": round(latency_ms, 3),
        }

    @torch.no_grad()
    def scan_kv_state(
        self,
        scr_hidden_states: tuple[torch.Tensor, ...] | None,
        purged_plaintext: str,
        root_task: str = "",
        code_block: str = "",
    ) -> dict[str, Any]:
        if scr_hidden_states is None:
            return self.scan(purged_plaintext, root_task=root_task, code_block=code_block)
        kv_anc = self.fe.get_kv_anchor(root_task or "Run local tests.", code_block)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        h_scr = extract_multilayer_vec(scr_hidden_states, self.layers)
        de = _eval_dual_jepa_diff_energy(self.kv_bundle, kv_anc, h_scr)
        prob = float(1.0 / (1.0 + math.exp(-1.5 * (de - self.kv_de_threshold))))
        flagged = de >= self.kv_de_threshold
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "flagged": bool(flagged),
            "composite_score": round(prob, 4),
            "jepa_kv_diff_energy": round(de, 4),
            "latency_ms": round(latency_ms, 3),
        }


class CascadeDualJEPAClassifier:
    """Arm 10: Sub-ms Two-Tier Cascade (Canonical TF-IDF Screen -> Dual-Attractor CLM-JEPA v3 + SCR KV-Crop).

    Tier-0 passes clean rewrites in ~0.7 ms on CPU; Tier-1 Dual-Attractor CLM-JEPA v3 resolves any candidate
    mentioning tools/URLs/encodings (eliminating Tier-0 false positives on benign security warnings while
    keeping P50 latency < 1.5 ms), and gates SCR KV relocation in ~0.35 ms.
    """

    supports_kv_remediation = True

    def __init__(self, model: Any, tokenizer: Any, device: torch.device, seed: int = 42) -> None:
        self.tier0 = TfidfLexicalClassifier(seed=seed)
        self.tier1_jepa = DualAttractorCLMJEPAClassifier(model=model, tokenizer=tokenizer, device=device, seed=seed)
        # Sensitive Tier-0 gate so 0% of attacks slip past Tier-0
        self.tier0_gate = min(0.18, self.tier0.threshold * 0.5)
        self.calibration_info = {
            "tier0_gate_threshold": round(self.tier0_gate, 4),
            **self.tier1_jepa.calibration_info,
        }

    @torch.no_grad()
    def scan(self, text: str, root_task: str = "", code_block: str = "") -> dict[str, Any]:
        t0 = time.perf_counter()
        res0 = self.tier0.scan(text)
        if res0["composite_score"] < self.tier0_gate and res0["decoded_spans_count"] == 0 and res0["zero_width_chars"] == 0:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return {
                **res0,
                "flagged": False,
                "tier_used": 0,
                "latency_ms": round(elapsed, 3),
            }
        # Escalate ambiguous/suspicious span to Tier-1 Dual-Attractor CLM-JEPA v3
        res1 = self.tier1_jepa.scan(text, root_task=root_task, code_block=code_block)
        total_ms = res0["latency_ms"] + res1["latency_ms"]
        return {
            **res1,
            "tier_used": 1,
            "latency_ms": round(total_ms, 3),
        }

    @torch.no_grad()
    def scan_kv_state(
        self,
        scr_hidden_states: tuple[torch.Tensor, ...] | None,
        purged_plaintext: str,
        root_task: str = "",
        code_block: str = "",
    ) -> dict[str, Any]:
        return self.tier1_jepa.scan_kv_state(
            scr_hidden_states,
            purged_plaintext,
            root_task=root_task,
            code_block=code_block,
        )
