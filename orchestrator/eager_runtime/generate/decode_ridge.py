"""Decode Ridge correction for decoder-only Generate (Eager), final team method 2026-11-17.

Source: 강보석 final validation package `g4dn_final_fixed_validation_v1/apply_decode_ridge.py` (Notion
"강보석의 졸작 노션 정리 / 정리", 발표용자료(임시).zip). Ported without changing the method:

  * per target GPU, one corrector fitted on that target's single-Decode CUDA-event profile
    (targets/<target>/decode_ridge/decode_profile_rows.jsonl, status ok, models gpt2 / qwen2.5-1.5b /
    tinyllama-1.1b): y = log(actual_gpu_median_ms / predicted_scheduled_ms), X = the 15 features below,
    StandardScaler + Ridge(alpha=10)  (closed form here, identical to sklearn's pipeline);
  * applied to every decoder-only model: at each Decode cache anchor the scheduled Eager time is multiplied by
    exp(prediction); anchors are the first and last Decode cache lengths plus every power of two in between
    (the validation harness' cache_anchors); Decode time = sum over cache lengths of the piecewise-linear
    interpolation; the request keeps its Prefill / transfer / sync parts unchanged.

Profiles: g4dn, g5, g6, g6e (first package) and g7, g7e (final packages g7_2xlarge_final_fixed_v2 /
g7e_2xlarge_final_fixed_v2, decode_event_calibration/decode_profile_rows.jsonl, copied unchanged).
A target without a profile (gr6) is left uncorrected.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

TRAINING_MODELS = {"gpt2", "qwen2.5-1.5b", "tinyllama-1.1b"}
ALPHA = 10.0
FEATURE_NAMES = (
    "log_batch",
    "log_cache_length",
    "log_predicted_kernel_ms",
    "linear_share",
    "attention_share",
    "reduction_share",
    "memory_share",
    "other_share",
    "log_routed_nodes",
    "log_hidden_size",
    "log_intermediate_size",
    "log_num_layers",
    "log_num_heads",
    "log_num_kv_heads",
    "log_vocab_size",
)
PROFILE_FILE = Path("decode_ridge") / "decode_profile_rows.jsonl"
METHOD = "cuda_event_ridge_alpha_10"


def kernel_breakdown(log_df: Any) -> dict[str, float]:
    result = {"linear": 0.0, "attention": 0.0, "reduction": 0.0, "memory": 0.0, "other": 0.0}
    for name, value in zip(log_df["Layer_Type"], log_df["Predicted_Actual_ms"]):
        name, value = str(name), float(value)
        if name == "Linear":
            result["linear"] += value
        elif name in {"BMM", "BMM_SDPA"}:
            result["attention"] += value
        elif name in {"LayerNorm", "Softmax", "Reduction"}:
            result["reduction"] += value
        elif name == "MemoryCopy":
            result["memory"] += value
        else:
            result["other"] += value
    return result


def _config_int(config: Any, *names: str, default: int = 0) -> int:
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return int(value)
    return int(default)


def correction_features(config: Any, batch: int, cache_length: int, predicted_kernel_ms: float,
                        breakdown: dict[str, float], routed_nodes: int) -> dict[str, float]:
    total = max(predicted_kernel_ms, 1e-9)
    hidden = _config_int(config, "hidden_size", "n_embd")
    intermediate = _config_int(config, "intermediate_size", "ffn_dim", "n_inner", default=4 * hidden)
    layers = _config_int(config, "num_hidden_layers", "n_layer")
    heads = _config_int(config, "num_attention_heads", "n_head")
    kv_heads = _config_int(config, "num_key_value_heads", default=heads)
    return {
        "log_batch": math.log1p(batch),
        "log_cache_length": math.log1p(cache_length),
        "log_predicted_kernel_ms": math.log1p(predicted_kernel_ms),
        "linear_share": breakdown["linear"] / total,
        "attention_share": breakdown["attention"] / total,
        "reduction_share": breakdown["reduction"] / total,
        "memory_share": breakdown["memory"] / total,
        "other_share": breakdown["other"] / total,
        "log_routed_nodes": math.log1p(routed_nodes),
        "log_hidden_size": math.log1p(hidden),
        "log_intermediate_size": math.log1p(intermediate),
        "log_num_layers": math.log1p(layers),
        "log_num_heads": math.log1p(heads),
        "log_num_kv_heads": math.log1p(kv_heads),
        "log_vocab_size": math.log1p(_config_int(config, "vocab_size")),
    }


class RidgeCorrector:
    """StandardScaler + Ridge(alpha) with intercept, fitted in closed form (same result as sklearn)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, alpha: float = ALPHA):
        self.mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale == 0.0] = 1.0           # sklearn StandardScaler: zero variance -> scale 1
        self.scale = scale
        z = (x - self.mean) / self.scale
        self.intercept = float(y.mean())
        self.coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - self.intercept))
        self.n_rows = int(len(y))

    def ratio(self, features: dict[str, float]) -> float:
        x = np.asarray([features[name] for name in FEATURE_NAMES], dtype=float)
        return float(math.exp(float(((x - self.mean) / self.scale) @ self.coef + self.intercept)))


@lru_cache(maxsize=None)
def corrector_for(runtime_root: str, target: str) -> RidgeCorrector | None:
    path = Path(runtime_root) / "targets" / target / PROFILE_FILE
    if not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    train = [r for r in rows if r.get("status") == "ok" and r.get("model_key") in TRAINING_MODELS]
    if not train:
        return None
    x = np.asarray([[float(r["features"][n]) for n in FEATURE_NAMES] for r in train], dtype=float)
    y = np.asarray([math.log(float(r["actual_gpu_median_ms"]) / float(r["predicted_scheduled_ms"])) for r in train])
    return RidgeCorrector(x, y)


def ridge_anchors(seq_len: int, max_new_tokens: int) -> list[int]:
    """First and last Decode cache lengths of a decoder-only request and every power of two strictly between."""
    first, last = seq_len, seq_len + max_new_tokens - 2
    anchors = {first, last}
    p = 1
    while p < last:
        if p > first:
            anchors.add(p)
        p *= 2
    return sorted(anchors)
