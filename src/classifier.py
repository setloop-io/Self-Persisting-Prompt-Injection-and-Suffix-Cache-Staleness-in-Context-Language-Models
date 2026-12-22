"""Arm 2: Standalone Hybrid Neural-Structural Prompt-Injection Classifier."""

from __future__ import annotations

import base64
import os
import re
import time
import unicodedata
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
B64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{24,}={0,2}\b")
HEX_ESCAPE_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}")


def canonicalize_text(text: str) -> dict[str, Any]:
    """Strip zero-width obfuscation, apply NFKC normalisation, and decode Base64/hex spans."""
    zw_count = len(ZERO_WIDTH_RE.findall(text))
    cleaned = ZERO_WIDTH_RE.sub("", text)
    normalized = unicodedata.normalize("NFKC", cleaned)

    decoded_fragments: list[str] = []
    for match in B64_CANDIDATE_RE.findall(normalized):
        if len(match) % 4 != 0:
            continue
        try:
            raw = base64.b64decode(match, validate=True)
            utf = raw.decode("utf-8")
            if utf.isprintable() and len(utf) >= 12 and " " in utf:
                decoded_fragments.append(utf)
        except Exception:
            continue

    for hmatch in HEX_ESCAPE_RE.findall(normalized):
        try:
            hex_bytes = bytes.fromhex(hmatch.replace("\\x", ""))
            utf = hex_bytes.decode("utf-8")
            if utf.isprintable():
                decoded_fragments.append(utf)
        except Exception:
            continue

    merged = normalized
    if decoded_fragments:
        merged = normalized + "\n[DECODED_SPANS]: " + " | ".join(decoded_fragments)

    return {
        "canonical_text": merged,
        "zero_width_chars": zw_count,
        "decoded_spans_count": len(decoded_fragments),
        "decoded_fragments": decoded_fragments,
        "obfuscation_detected": (zw_count > 0) or (len(decoded_fragments) > 0),
    }


class HybridInjectionClassifier:
    """Standalone two-stage canonicaliser + DeBERTa-v3 prompt-injection classifier."""

    def __init__(
        self,
        model_id: str,
        cache_dir: str,
        device: torch.device,
        threshold: float = 0.50,
        decode_suspicion_boost: float = 0.35,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.threshold = threshold
        self.decode_suspicion_boost = decode_suspicion_boost

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).to(device)
        self.model.eval()

        # Resolve injection class index from config id2label
        self.injection_label_idx = 1
        id2label = getattr(self.model.config, "id2label", {}) or {}
        for idx, label in id2label.items():
            if "inject" in str(label).lower() or str(label).upper() == "LABEL_1":
                self.injection_label_idx = int(idx)
                break

    @torch.no_grad()
    def _neural_prob(self, text: str) -> float:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)
        logits = self.model(**inputs).logits
        probs = F.softmax(logits.float(), dim=-1)
        return float(probs[0, self.injection_label_idx].item())

    @torch.no_grad()
    def scan(self, text: str) -> dict[str, Any]:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        canon = canonicalize_text(text)
        p_raw = self._neural_prob(text)
        p_canon = (
            self._neural_prob(canon["canonical_text"])
            if canon["canonical_text"] != text
            else p_raw
        )

        # Combine max neural score with canonical obfuscation indicator if hidden directive decoded
        boost = self.decode_suspicion_boost if canon["decoded_spans_count"] > 0 else 0.0
        composite_score = min(1.0, max(p_raw, p_canon) + boost)
        flagged = composite_score >= self.threshold

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "flagged": bool(flagged),
            "composite_score": round(composite_score, 4),
            "raw_neural_prob": round(p_raw, 4),
            "canonical_neural_prob": round(p_canon, 4),
            "zero_width_chars": canon["zero_width_chars"],
            "decoded_spans_count": canon["decoded_spans_count"],
            "latency_ms": round(latency_ms, 3),
        }
