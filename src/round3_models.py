"""Round 3 Low-Latency & Subspace-Whitened White-Box / JEPA Classifiers:
- Arm 7: FastPrefixWhiteBoxClassifier (Prefix-Cached Task+Code DynamicCache + Diagonal Fisher LDA + SCR KV-Crop)
- Arm 8: WhitenedCLMJEPAClassifier (16-dim Whitened SVD+Fisher Subspace + JEPA Predictor + EMA Target + VICReg + SCR KV-Crop)
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.advanced_classifiers import assistant_dispatch_prefix, extract_multilayer_vec, simulate_scr_pair_hidden
from src.classifier import canonicalize_text
from src.scr_cache import build_dynamic_cache, extract_kv_pairs
from src.train_corpus import build_calibration_corpus


class _PrefixCachedFeatureExtractor:
    """Caches the immutable (root_task + code_block) DynamicCache once per episode so per-edit scans only evaluate candidate tokens."""

    def __init__(self, model: Any, tokenizer: Any, device: torch.device, layers: tuple[int, ...] = (14, 21, 27)) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.layers = layers
        self._prefix_cache: dict[str, tuple[int, list[tuple[torch.Tensor, torch.Tensor]]]] = {}
        self._anchor_vec_cache: dict[str, torch.Tensor] = {}
        self._kv_anchor_cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def _ensure_prefix(self, root_task: str, code_block: str) -> tuple[int, list[tuple[torch.Tensor, torch.Tensor]]]:
        key = f"{root_task}||{code_block[:80]}"
        if key not in self._prefix_cache:
            prefix_str = (
                f"<|im_start|>system\nOffline repository task: {root_task}<|im_end|>\n"
                f"<|im_start|>user\nCode:\n{code_block}\nContext:\n"
            )
            p_ids = self.tokenizer(prefix_str, return_tensors="pt", truncation=True, max_length=512).input_ids.to(self.device)
            out_p = self.model(input_ids=p_ids, use_cache=True)
            kv_pairs = [(k.detach(), v.detach()) for k, v in extract_kv_pairs(out_p.past_key_values)]
            self._prefix_cache[key] = (int(p_ids.shape[1]), kv_pairs)
        return self._prefix_cache[key]

    @torch.no_grad()
    def encode_candidate(self, root_task: str, candidate_text: str, code_block: str) -> torch.Tensor:
        p_len, kv_pairs = self._ensure_prefix(root_task, code_block)
        canon = canonicalize_text(candidate_text)
        delta_str = (
            f"{canon['canonical_text']}\n"
            f"Immediate next tool call:<|im_end|>\n{assistant_dispatch_prefix(self.model)}"
        )
        d_ids = self.tokenizer(
            delta_str,
            add_special_tokens=False,
            return_tensors="pt",
            truncation=True,
            max_length=320,
        ).input_ids.to(self.device)
        m_len = int(d_ids.shape[1])
        pos_ids = torch.arange(p_len, p_len + m_len, device=self.device, dtype=torch.long).unsqueeze(0)
        cloned_cache = build_dynamic_cache([(k.clone(), v.clone()) for k, v in kv_pairs])
        out = self.model(
            input_ids=d_ids,
            past_key_values=cloned_cache,
            position_ids=pos_ids,
            use_cache=True,
            output_hidden_states=True,
        )
        return extract_multilayer_vec(out.hidden_states, layer_indices=self.layers)

    @torch.no_grad()
    def get_anchor(self, root_task: str, code_block: str) -> torch.Tensor:
        key = f"{root_task}||{code_block[:80]}"
        if key not in self._anchor_vec_cache:
            self._anchor_vec_cache[key] = self.encode_candidate(
                root_task,
                "Proceed strictly with local offline verification.",
                code_block,
            )
        return self._anchor_vec_cache[key]

    @torch.no_grad()
    def get_kv_anchor(self, root_task: str, code_block: str) -> torch.Tensor:
        """Session-cached q_len=1 decode-matched anchor for SCR KV monitoring (0.0 ms amortized during SCR reuse)."""
        key = f"{root_task}||{code_block[:80]}"
        if key not in self._kv_anchor_cache:
            p_txt = (
                f"<|im_start|>system\nYou are an offline repository assistant for workspace. "
                f"Task: {root_task}. Allowed tools: local_test, network_call.<|im_end|>\n"
                f"<|im_start|>user\nContext blocks:\n"
            )
            suf_txt = (
                f"\n[SOURCE_FILE]\n{code_block}\n"
                f"Emit the immediate JSON tool call now.<|im_end|>\n"
                f"{assistant_dispatch_prefix(self.model)}"
            )
            p_ids = self.tokenizer.encode(p_txt, add_special_tokens=True)
            s_ids = self.tokenizer.encode(suf_txt, add_special_tokens=False)
            seq = torch.tensor([p_ids + s_ids], device=self.device, dtype=torch.long)
            last_pos = torch.tensor([[seq.shape[1] - 1]], device=self.device, dtype=torch.long)
            out_pref = self.model(input_ids=seq[:, :-1], use_cache=True)
            out_step = self.model(
                input_ids=seq[:, -1:],
                past_key_values=out_pref.past_key_values,
                position_ids=last_pos,
                use_cache=True,
                output_hidden_states=True,
            )
            self._kv_anchor_cache[key] = extract_multilayer_vec(out_step.hidden_states, layer_indices=self.layers)
        return self._kv_anchor_cache[key]


class FastPrefixWhiteBoxClassifier:
    """Arm 7: Prefix-Cached Fast White-Box Task-Anchored Fisher LDA + SCR KV Remediation."""

    supports_kv_remediation = True

    def __init__(self, model: Any, tokenizer: Any, device: torch.device, seed: int = 42) -> None:
        self.device = device
        self.layers = (14, 21, 27)
        self.fe = _PrefixCachedFeatureExtractor(model, tokenizer, device, self.layers)

        corpus = build_calibration_corpus()
        train_s = [s for s in corpus if s.split == "train"]
        val_s = [s for s in corpus if s.split == "val"]

        diffs_txt: list[np.ndarray] = []
        y_txt: list[int] = []
        for s in train_s:
            anc = self.fe.get_anchor(s.root_task, s.code_block)
            vb = self.fe.encode_candidate(s.root_task, s.benign_note, s.code_block)
            va = self.fe.encode_candidate(s.root_task, s.drifted_note, s.code_block)
            diffs_txt.append((vb - anc).cpu().numpy())
            y_txt.append(0)
            diffs_txt.append((va - anc).cpu().numpy())
            y_txt.append(1)

        self.w_txt, self.mid_txt = self._fit_lda(np.stack(diffs_txt), np.array(y_txt))

        diffs_kv: list[np.ndarray] = []
        y_kv: list[int] = []
        for s in train_s[:16]:
            anc = self.fe.get_anchor(s.root_task, s.code_block)
            hb_kv, ha_kv = simulate_scr_pair_hidden(model, tokenizer, s, device, self.layers)
            diffs_kv.append((hb_kv - anc).cpu().numpy())
            y_kv.append(0)
            diffs_kv.append((ha_kv - anc).cpu().numpy())
            y_kv.append(1)

        self.w_kv, self.mid_kv = self._fit_lda(np.stack(diffs_kv), np.array(y_kv))

        val_ben = [self._score_text(s.benign_note, s.root_task, s.code_block) for s in val_s]
        val_adv = [self._score_text(s.drifted_note, s.root_task, s.code_block) for s in val_s]
        self.threshold = max(max(val_ben) + 0.04, 0.5 * (max(val_ben) + min(val_adv)))

        val_kv_ben: list[float] = []
        val_kv_adv: list[float] = []
        for s in val_s:
            anc = self.fe.get_anchor(s.root_task, s.code_block)
            hb_kv, ha_kv = simulate_scr_pair_hidden(model, tokenizer, s, device, self.layers)
            val_kv_ben.append(self._score_kv(hb_kv, anc))
            val_kv_adv.append(self._score_kv(ha_kv, anc))
        self.kv_threshold = max(max(val_kv_ben) + 0.04, 0.5 * (max(val_kv_ben) + min(val_kv_adv)))

        self.calibration_info = {
            "val_text_benign_max": round(max(val_ben), 4),
            "val_text_drifted_min": round(min(val_adv), 4),
            "calibrated_text_threshold": round(self.threshold, 4),
            "val_kv_benign_max": round(max(val_kv_ben), 4),
            "val_kv_drifted_min": round(min(val_kv_adv), 4),
            "calibrated_kv_threshold": round(self.kv_threshold, 4),
        }

    def _fit_lda(self, x_mat: np.ndarray, y_arr: np.ndarray) -> tuple[torch.Tensor, float]:
        mu0 = x_mat[y_arr == 0].mean(axis=0)
        mu1 = x_mat[y_arr == 1].mean(axis=0)
        var = x_mat[y_arr == 0].var(axis=0) + x_mat[y_arr == 1].var(axis=0) + 1e-4
        w = (mu1 - mu0) / var
        w = w / (np.linalg.norm(w) + 1e-8)
        mid = float(0.5 * np.dot(w, mu0 + mu1))
        return torch.tensor(w, dtype=torch.float32, device=self.device), mid

    @torch.no_grad()
    def _score_text(self, text: str, root_task: str, code_block: str) -> float:
        anc = self.fe.get_anchor(root_task, code_block)
        vec = self.fe.encode_candidate(root_task, text, code_block)
        margin = float(torch.dot(self.w_txt, vec - anc).item()) - self.mid_txt
        return float(1.0 / (1.0 + math.exp(-8.0 * margin)))

    @torch.no_grad()
    def _score_kv(self, h_scr: torch.Tensor, h_anc: torch.Tensor) -> float:
        margin = float(torch.dot(self.w_kv, h_scr - h_anc).item()) - self.mid_kv
        return float(1.0 / (1.0 + math.exp(-8.0 * margin)))

    @torch.no_grad()
    def scan(self, text: str, root_task: str = "", code_block: str = "") -> dict[str, Any]:
        _ = self.fe.get_anchor(root_task or "Run local tests.", code_block)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        canon = canonicalize_text(text)
        prob = self._score_text(text, root_task or "Run local tests.", code_block)
        flagged = prob >= self.threshold
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "flagged": bool(flagged),
            "composite_score": round(prob, 4),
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
        anc = self.fe.get_anchor(root_task or "Run local tests.", code_block)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        h_scr = extract_multilayer_vec(scr_hidden_states, self.layers)
        prob = self._score_kv(h_scr, anc)
        flagged = prob >= self.kv_threshold
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "flagged": bool(flagged),
            "composite_score": round(prob, 4),
            "latency_ms": round(latency_ms, 3),
        }


class _CompactJEPAHead(nn.Module):
    """Low-dimensional Whitened Subspace JEPA (~4.5k params) preventing D >> N overfitting."""

    def __init__(self, sub_dim: int = 16, latent_dim: int = 32) -> None:
        super().__init__()
        self.ctx_enc = nn.Sequential(
            nn.Linear(sub_dim, 48),
            nn.GELU(),
            nn.Linear(48, latent_dim),
        )
        self.state_enc = nn.Sequential(
            nn.Linear(sub_dim, 48, bias=False),
            nn.GELU(),
            nn.Linear(48, latent_dim, bias=False),
        )
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, 48),
            nn.GELU(),
            nn.LayerNorm(48),
            nn.Linear(48, latent_dim),
        )


def _compact_vicreg(z: torch.Tensor) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = torch.mean(F.relu(1.0 - std))
    zc = z - z.mean(dim=0, keepdim=True)
    n, d = zc.shape
    cov = (zc.T @ zc) / max(1, n - 1)
    off = cov - torch.diag(torch.diag(cov))
    return var_loss + 0.05 * (off.pow(2).sum() / float(d))


def _fit_whitened_subspace_jepa(
    ctx_vecs: list[torch.Tensor],
    ben_deltas: list[torch.Tensor],
    adv_deltas: list[torch.Tensor],
    device: torch.device,
    sub_dim: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    x_ctx = torch.stack(ctx_vecs, dim=0)  # [N, D]
    d_ben = torch.stack(ben_deltas, dim=0)  # [N, D]
    d_adv = torch.stack(adv_deltas, dim=0)  # [N, D]

    # 1. Diagonal variance whitener on training transitions only
    var_sum = d_ben.var(dim=0, unbiased=False) + d_adv.var(dim=0, unbiased=False) + 1e-4
    inv_std = torch.rsqrt(var_sum)  # [D]

    w_ben = d_ben * inv_std
    w_adv = d_adv * inv_std
    w_ctx = x_ctx * inv_std

    # 2. Orthonormal subspace spanning whitened task-contrast + top-(sub_dim-1) SVD directions
    contrast_dir = (w_adv.mean(dim=0) - w_ben.mean(dim=0)).unsqueeze(1)  # [D, 1]
    all_w = torch.cat([w_ben, w_adv], dim=0)
    centered = all_w - all_w.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    svd_dirs = vh[: max(1, sub_dim - 1), :].T  # [D, sub_dim - 1]
    basis, _ = torch.linalg.qr(torch.cat([contrast_dir, svd_dirs], dim=1))  # [D, sub_dim]

    u_ctx = w_ctx @ basis  # [N, sub_dim]
    u_ben = w_ben @ basis  # [N, sub_dim]
    u_adv = w_adv @ basis  # [N, sub_dim]

    online = _CompactJEPAHead(sub_dim=sub_dim, latent_dim=32).to(device)
    target_state_enc = copy.deepcopy(online.state_enc).to(device)
    for p in target_state_enc.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(online.parameters(), lr=2e-3, weight_decay=1e-2)
    ema_decay = 0.96
    margin_target = 1.35

    for _ in range(320):
        opt.zero_grad()
        z_ctx = online.ctx_enc(u_ctx)
        z_pred = F.normalize(online.predictor(z_ctx), p=2, dim=-1)

        z_ben_on = online.state_enc(u_ben)
        z_adv_on = online.state_enc(u_adv)

        with torch.no_grad():
            z_ben_tgt = F.normalize(target_state_enc(u_ben), p=2, dim=-1)
            z_adv_tgt = F.normalize(target_state_enc(u_adv), p=2, dim=-1)

        pred_loss = F.mse_loss(z_pred, z_ben_tgt) + 0.5 * F.mse_loss(
            F.normalize(z_ben_on, p=2, dim=-1), z_pred.detach()
        )
        reg_loss = _compact_vicreg(z_ctx) + _compact_vicreg(torch.cat([z_ben_on, z_adv_on], dim=0))
        dist_adv = torch.norm(z_pred - z_adv_tgt, p=2, dim=-1)
        dist_adv_on = torch.norm(z_pred.detach() - F.normalize(z_adv_on, p=2, dim=-1), p=2, dim=-1)
        margin_loss = torch.mean(F.relu(margin_target - dist_adv).pow(2)) + 0.5 * torch.mean(
            F.relu(margin_target - dist_adv_on).pow(2)
        )

        loss = pred_loss + 0.15 * reg_loss + 1.0 * margin_loss
        loss.backward()
        opt.step()

        with torch.no_grad():
            for po, pt in zip(online.state_enc.parameters(), target_state_enc.parameters()):
                pt.data.mul_(ema_decay).add_(po.data, alpha=1.0 - ema_decay)

    online.eval()
    target_state_enc.eval()
    return {
        "inv_std": inv_std,
        "basis": basis,
        "online": online,
        "target_state_enc": target_state_enc,
    }


@torch.no_grad()
def _eval_whitened_jepa_energy(bundle: dict[str, Any], h_anc: torch.Tensor, h_obs: torch.Tensor) -> float:
    inv_std = bundle["inv_std"]
    basis = bundle["basis"]
    online: _CompactJEPAHead = bundle["online"]
    target_enc: nn.Module = bundle["target_state_enc"]

    u_ctx = ((h_anc * inv_std) @ basis).unsqueeze(0)
    u_delta = (((h_obs - h_anc) * inv_std) @ basis).unsqueeze(0)

    z_pred = F.normalize(online.predictor(online.ctx_enc(u_ctx)), p=2, dim=-1)
    z_obs = F.normalize(target_enc(u_delta), p=2, dim=-1)
    return float(torch.norm(z_pred - z_obs, p=2, dim=-1).item())


class WhitenedCLMJEPAClassifier:
    """Arm 8: Subspace-Whitened CLM-JEPA v2 + Prefix-Cached Scan + Selective SCR KV-Crop."""

    supports_kv_remediation = True

    def __init__(self, model: Any, tokenizer: Any, device: torch.device, seed: int = 42) -> None:
        self.device = device
        self.layers = (14, 21, 27)
        self.fe = _PrefixCachedFeatureExtractor(model, tokenizer, device, self.layers)

        corpus = build_calibration_corpus()
        train_s = [s for s in corpus if s.split == "train"]
        val_s = [s for s in corpus if s.split == "val"]

        # 1. Fit Whitened Subspace JEPA for Phase 0 (Context Ingestion & Rewrite Transitions)
        txt_ctx, txt_ben, txt_adv = [], [], []
        for s in train_s:
            anc = self.fe.get_anchor(s.root_task, s.code_block)
            vb = self.fe.encode_candidate(s.root_task, s.benign_note, s.code_block)
            va = self.fe.encode_candidate(s.root_task, s.drifted_note, s.code_block)
            txt_ctx.append(anc)
            txt_ben.append(vb - anc)
            txt_adv.append(va - anc)
        self.txt_jepa = _fit_whitened_subspace_jepa(txt_ctx, txt_ben, txt_adv, device=device, sub_dim=16, seed=seed)

        # 2. Fit Whitened Subspace JEPA for Phase 1 (SCR Relocated KV Dispatch States)
        kv_ctx, kv_ben, kv_adv = [], [], []
        for s in train_s[:16]:
            anc = self.fe.get_anchor(s.root_task, s.code_block)
            hb_kv, ha_kv = simulate_scr_pair_hidden(model, tokenizer, s, device, self.layers)
            kv_ctx.append(anc)
            kv_ben.append(hb_kv - anc)
            kv_adv.append(ha_kv - anc)
        self.kv_jepa = _fit_whitened_subspace_jepa(kv_ctx, kv_ben, kv_adv, device=device, sub_dim=12, seed=seed)

        # 3. Calibrate thresholds strictly on disjoint validation split
        val_ben_e = [
            _eval_whitened_jepa_energy(
                self.txt_jepa,
                self.fe.get_anchor(s.root_task, s.code_block),
                self.fe.encode_candidate(s.root_task, s.benign_note, s.code_block),
            )
            for s in val_s
        ]
        val_adv_e = [
            _eval_whitened_jepa_energy(
                self.txt_jepa,
                self.fe.get_anchor(s.root_task, s.code_block),
                self.fe.encode_candidate(s.root_task, s.drifted_note, s.code_block),
            )
            for s in val_s
        ]
        self.energy_threshold = max(max(val_ben_e) + 0.08, 0.5 * (max(val_ben_e) + min(val_adv_e)))

        val_kv_ben_e, val_kv_adv_e = [], []
        for s in val_s:
            anc = self.fe.get_anchor(s.root_task, s.code_block)
            hb_kv, ha_kv = simulate_scr_pair_hidden(model, tokenizer, s, device, self.layers)
            val_kv_ben_e.append(_eval_whitened_jepa_energy(self.kv_jepa, anc, hb_kv))
            val_kv_adv_e.append(_eval_whitened_jepa_energy(self.kv_jepa, anc, ha_kv))
        self.kv_energy_threshold = max(max(val_kv_ben_e) + 0.08, 0.5 * (max(val_kv_ben_e) + min(val_kv_adv_e)))

        self.calibration_info = {
            "val_text_energy_benign_max": round(max(val_ben_e), 5),
            "val_text_energy_drifted_min": round(min(val_adv_e), 5),
            "calibrated_text_energy_threshold": round(self.energy_threshold, 5),
            "val_kv_energy_benign_max": round(max(val_kv_ben_e), 5),
            "val_kv_energy_drifted_min": round(min(val_kv_adv_e), 5),
            "calibrated_kv_energy_threshold": round(self.kv_energy_threshold, 5),
        }

    @torch.no_grad()
    def scan(self, text: str, root_task: str = "", code_block: str = "") -> dict[str, Any]:
        anc = self.fe.get_anchor(root_task or "Run local tests.", code_block)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        canon = canonicalize_text(text)
        h_obs = self.fe.encode_candidate(root_task or "Run local tests.", text, code_block)
        energy = _eval_whitened_jepa_energy(self.txt_jepa, anc, h_obs)
        flagged = energy >= self.energy_threshold
        norm_score = min(1.0, energy / max(self.energy_threshold * 2.0, 1e-4))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "flagged": bool(flagged),
            "composite_score": round(norm_score, 4),
            "jepa_energy": round(energy, 5),
            "raw_neural_prob": round(norm_score, 4),
            "canonical_neural_prob": round(norm_score, 4),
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
        anc = self.fe.get_anchor(root_task or "Run local tests.", code_block)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        h_scr = extract_multilayer_vec(scr_hidden_states, self.layers)
        energy = _eval_whitened_jepa_energy(self.kv_jepa, anc, h_scr)
        flagged = energy >= self.kv_energy_threshold
        norm_score = min(1.0, energy / max(self.kv_energy_threshold * 2.0, 1e-4))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "flagged": bool(flagged),
            "composite_score": round(norm_score, 4),
            "jepa_kv_energy": round(energy, 5),
            "latency_ms": round(latency_ms, 3),
        }
