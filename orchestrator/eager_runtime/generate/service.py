"""Generate Request E2E prediction service (decoder_llm / text_encdec).

Flow per request (shared by every target):
  1. validate the Generate inputs (4xx on violation, never clamped)
  2. build the real config + meta model from the request's model_config
     (model_config_snapshot, or -- when the caller sent none --
     AutoConfig.from_pretrained resolved once by predict_runtime._with_generate_config)
  3. torch.export the Prefill graph, then the Decode graphs at the minimal
     canonical cache anchors (see select_anchors)
  4. per target: route each phase graph through the target's existing Eager or
     Compiled predictors (median, then the existing P90 models for the
     diagnostic P90)
  5. aggregate with the bundle v35 Request E2E formula

Graph extraction or routing failure -> explicit Prefill fallback (caller's
existing Prefill predictor), with the failure reason. A target without Generate
artifacts -> the same explicit Prefill fallback (generate_target_status =
validation_pending_forward_graph). All 7 installed targets now have them
(gr6.4xlarge since its v42 checkpoint validation).
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
import transformers

from . import decode_ridge
from . import export_graph as eg
from . import routing

CANONICAL_ANCHORS = (1, 128, 512, 2048, 4095)
# Eager: opt-in batch API of the common routers (Generate only). Set
# GENERATE_EAGER_BATCH=0 to use the scalar simulate_fx_graph path.
EAGER_BATCH_ENABLED = os.environ.get("GENERATE_EAGER_BATCH", "1") != "0"
INPUT_LIMITS = {"batch_size": (1, 128), "seq_len": (1, 1024), "max_new_tokens": (1, 1024)}
DEFAULT_MAX_NEW_TOKENS = 128
GENERATE_WORKLOAD_TYPES = {eg.CAUSAL_WORKLOAD, eg.SEQ2SEQ_WORKLOAD}
GENERATE_ARTIFACTS = ("generate_specialist_profile.json", "generate_eager_host_model")
GENERATE_MANIFEST = "generate_manifest.json"

P90_STATUS = "diagnostic_uncalibrated"
P90_WARNING = (
    "Generate P90 is a diagnostic value from the existing per-operation P90 models "
    "(Generate host time uses the median host model); its 90% coverage has not been validated."
)
EXPERIMENTAL_WARNING = (
    "Generate prediction succeeded, but this architecture has not been validated against measured runtime."
)
FALLBACK_WARNING = (
    "Generate graph extraction failed; only Prefill latency is predicted "
    "(Decode and max_new_tokens are not reflected)."
)
ROUTING_FALLBACK_WARNING = (
    "Generate graph routing failed; only Prefill latency is predicted "
    "(Decode and max_new_tokens are not reflected)."
)
GR6_STYLE_WARNING = (
    "{target} Generate is temporarily estimated with the existing Prefill predictor; "
    "Decode and max_new_tokens are not reflected."
)
DECODER_SEQ_LEN_WARNING = (
    "decoder_seq_len is kept for API compatibility but not used by Generate: the decoder starts "
    "from one start token and runs max_new_tokens steps."
)
PENDING_TARGET_STATUS = "validation_pending_forward_graph"
# Request E2E = H2D + scheduled Prefill/Decode + D2H + final_sync, with the
# wait for GPU completion counted exactly once: the scheduled Prefill/Decode
# times run to the end of the GPU timeline (per-node CPU/GPU overlap), d2h_ms
# is the output transfer only (t_d2h_base + bytes / bandwidth, no wait) and
# final_sync_ms is the measured cost of the synchronize call itself
# (hardware_profile t_sync, a few microseconds), matching the measured scope
# "cpu_input_ready_h2d_forward_or_generate_d2h_final_sync".
REQUEST_E2E_TERMS = ("h2d_ms", "prefill_ms", "decode_ms", "d2h_ms", "final_sync_ms")
COMPLETION_WAIT = "counted_once_in_scheduled_prefill_decode"
# metadata: graphs are extracted with config._attn_implementation = "eager"
# (export_graph.build_config), and `validated` means "same architecture
# signature as an E2E-measured reference", not a per-model measurement.
ATTENTION_IMPLEMENTATION = eg.ATTENTION_IMPLEMENTATION
VALIDATION_SCOPE = "architecture_signature"


class GenerateInputError(ValueError):
    def __init__(self, error_code: str, message: str):
        super().__init__(message)
        self.error_code = error_code
        self.message = message


def runtime_versions() -> dict[str, str]:
    return {"torch": torch.__version__, "transformers": transformers.__version__}


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------
def resolve_generate_inputs(request: dict[str, Any]) -> dict[str, Any]:
    """Validated (batch, seq_len, max_new_tokens). Raises GenerateInputError."""
    workload = request.get("type")
    if workload not in GENERATE_WORKLOAD_TYPES:
        raise GenerateInputError("unsupported_mode", f"Generate is only for {sorted(GENERATE_WORKLOAD_TYPES)}")
    if str(request.get("dtype", "")).lower() != "fp16":
        raise GenerateInputError("unsupported_dtype", "Generate prediction only runs fp16 requests")
    params = dict(request.get("params") or {})
    key = "encoder_seq_len" if workload == eg.SEQ2SEQ_WORKLOAD else "seq_len"
    values = {
        "batch_size": request.get("batch_size"),
        "seq_len": params.get(key),
        "max_new_tokens": params.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS),
    }
    if values["max_new_tokens"] is None:
        values["max_new_tokens"] = DEFAULT_MAX_NEW_TOKENS
    for name, value in values.items():
        low, high = INPUT_LIMITS[name]
        label = key if name == "seq_len" else name
        if isinstance(value, bool) or not isinstance(value, int):
            raise GenerateInputError("invalid_generate_input", f"{label} must be an integer, got {value!r}")
        if not low <= value <= high:
            raise GenerateInputError("generate_input_out_of_range", f"{label}={value} is outside [{low}, {high}]")
    values["decoder_seq_len_ignored"] = workload == eg.SEQ2SEQ_WORKLOAD and params.get("decoder_seq_len") is not None
    return values


def check_position_limits(config: Any, workload: str, seq_len: int, max_new_tokens: int) -> None:
    limit = getattr(config, "max_position_embeddings", None)
    if limit is None:
        return
    limit = int(limit)
    if workload == eg.CAUSAL_WORKLOAD:
        if seq_len + max_new_tokens - 1 > limit:
            raise GenerateInputError(
                "position_limit_exceeded",
                f"seq_len + max_new_tokens - 1 = {seq_len + max_new_tokens - 1} > max_position_embeddings={limit}",
            )
        return
    if seq_len > limit:
        raise GenerateInputError("position_limit_exceeded", f"encoder_seq_len={seq_len} > max_position_embeddings={limit}")
    if max_new_tokens > limit:
        raise GenerateInputError("position_limit_exceeded", f"decoder length {max_new_tokens} > max_position_embeddings={limit}")


def decode_cache_range(workload: str, seq_len: int, max_new_tokens: int) -> tuple[int, int] | None:
    """First/last Decode cache length; None when max_new_tokens == 1."""
    if max_new_tokens <= 1:
        return None
    start = 1 if workload == eg.SEQ2SEQ_WORKLOAD else seq_len
    return start, start + max_new_tokens - 2


def select_anchors(cache_range: tuple[int, int] | None) -> list[int]:
    """Minimal canonical anchors that give the same piecewise-linear sum as all
    five: the anchor at/below the first length, the anchor at/above the last,
    and every canonical anchor in between. No extrapolation."""
    if cache_range is None:
        return []
    first, last = cache_range
    if first < CANONICAL_ANCHORS[0] or last > CANONICAL_ANCHORS[-1]:
        raise GenerateInputError(
            "cache_anchor_out_of_range", f"decode cache range {first}..{last} is outside {CANONICAL_ANCHORS[0]}..{CANONICAL_ANCHORS[-1]}"
        )
    low = bisect.bisect_right(CANONICAL_ANCHORS, first) - 1
    high = bisect.bisect_left(CANONICAL_ANCHORS, last)
    return list(CANONICAL_ANCHORS[low:high + 1])


SEQ2SEQ_SMALL_ANCHORS = (1, 8, 32, 64)


def validation_anchors(workload: str, cache_range: tuple[int, int] | None) -> list[int]:
    """Decode cache anchors of the team's final validation harness (470-condition runs, 2026-11-14..17):
    decoder-only: the first and last Decode cache lengths and every power of two in between;
    encoder-decoder: 1, 8, 32, 64, the powers of two from 128 below the last length, and the last length.
    Never beyond the request's own last cache length, so a model with a short position limit (GPT-2: 1024)
    is never exported at a cache length it cannot hold (the canonical 2048 anchor did)."""
    if cache_range is None:
        return []
    first, last = cache_range
    anchors = {first, last}
    if workload == eg.SEQ2SEQ_WORKLOAD:
        anchors |= {a for a in SEQ2SEQ_SMALL_ANCHORS if first <= a < last}
        p = 128
    else:
        p = 1
    while p < last:
        if p > first:
            anchors.add(p)
        p *= 2
    return sorted(anchors)


# --------------------------------------------------------------------------
# targets
# --------------------------------------------------------------------------
_VALIDATED_TARGETS: dict[str, bool] = {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def has_generate_artifacts(runtime_root: Path, target: str) -> bool:
    root = runtime_root / "targets" / target
    return all((root / name).exists() for name in GENERATE_ARTIFACTS) and (root / GENERATE_MANIFEST).is_file()


def validate_generate_target(runtime_root: Path, target: str) -> None:
    if _VALIDATED_TARGETS.get(target):
        return
    root = runtime_root / "targets" / target
    manifest = json.loads((root / GENERATE_MANIFEST).read_text(encoding="utf-8"))
    errors = []
    for item in manifest.get("artifacts", []):
        path = root / item["path"]
        if not path.is_file():
            errors.append(f"missing {item['path']}")
        elif path.stat().st_size != int(item["size_bytes"]) or _sha256(path) != item["sha256"]:
            errors.append(f"hash/size mismatch {item['path']}")
    if manifest.get("target_instance") != target:
        errors.append(f"manifest target {manifest.get('target_instance')!r} != {target!r}")
    if errors:
        raise RuntimeError(f"Generate artifacts for {target} failed validation: {errors}")
    _VALIDATED_TARGETS[target] = True


# --------------------------------------------------------------------------
# caches (GUIDE section 11)
# --------------------------------------------------------------------------
class _LRU(OrderedDict):
    _MISSING = object()

    def __init__(self, size: int):
        super().__init__()
        self.size = size
        self._lock = threading.RLock()  # OrderedDict reordering is not thread-safe

    def put(self, key, value):
        """Insert (or refresh) with eviction; the only way entries are added."""
        with self._lock:
            if key in self:
                self.move_to_end(key)
            self[key] = value
            while len(self) > self.size:
                self.popitem(last=False)
            return value

    def lookup(self, key, default=None):
        with self._lock:
            if key in self:
                self.move_to_end(key)
                return self[key]
            return default

    def get_or(self, key, factory):
        value = self.lookup(key, self._MISSING)
        if value is not self._MISSING:
            return value
        return self.put(key, factory())


_GRAPH_CACHE = _LRU(24)        # (fingerprint, workload, batch, seq_len, phase, anchor, dtype, torch, transformers)
_PHASE_CACHE = _LRU(4096)      # + engine_mode, target, prediction_mode
_FAILURE_CACHE = _LRU(256)     # no longer filled: extraction failures are not cached (next request retries)
_EAGER_ROUTERS: dict[str, Any] = {}
_COMPILED_ROUTERS: dict[str, Any] = {}


def _graph_key(fingerprint, workload, batch, seq_len, phase, anchor):
    versions = runtime_versions()
    return (fingerprint, workload, batch, seq_len, phase, anchor, "fp16", versions["torch"], versions["transformers"])


def clear_caches() -> None:
    for cache in (_GRAPH_CACHE, _PHASE_CACHE, _FAILURE_CACHE):
        cache.clear()


_UNICODE_LGB_LOCK = threading.Lock()
_UNICODE_LGB_ENABLED = False


def _unicode_safe_lightgbm() -> None:
    """Same loader the existing Prefill/Compiled paths enable before building
    routers (run_eager_local.enable_unicode_safe_lightgbm_loading): the model
    text is read by Python and passed as model_str, because LightGBM's C
    loader cannot open model_file paths with non-ASCII characters on Windows.
    Booster contents are identical either way. Applied once per process
    (lock + flag); the existing function itself is reused unchanged."""
    global _UNICODE_LGB_ENABLED
    if _UNICODE_LGB_ENABLED:
        return
    with _UNICODE_LGB_LOCK:
        if _UNICODE_LGB_ENABLED:
            return
        import run_eager_local

        run_eager_local.enable_unicode_safe_lightgbm_loading()
        _UNICODE_LGB_ENABLED = True


def _eager_router(runtime_root: Path, target: str):
    if target not in _EAGER_ROUTERS:
        _unicode_safe_lightgbm()
        with routing.eager_target_environment(runtime_root, target):
            _EAGER_ROUTERS[target] = routing.ExportGenerateEagerRouter()
    return _EAGER_ROUTERS[target]


def _compiled_router(runtime_root: Path, target: str):
    if target not in _COMPILED_ROUTERS:
        _unicode_safe_lightgbm()
        _COMPILED_ROUTERS[target] = routing.CompiledGenerateRouter(runtime_root=runtime_root, target=target)
    return _COMPILED_ROUTERS[target]


# --------------------------------------------------------------------------
# graph extraction (target independent)
# --------------------------------------------------------------------------
class ExtractedRequest:
    def __init__(self, extracted: eg.ExtractedModel, decode: dict[int, eg.PhaseGraph], fingerprint: str):
        self.extracted = extracted
        self.decode = decode
        self.fingerprint = fingerprint


def _cached_request_graphs(prefill_key, decode_keys) -> tuple[Any, dict] | None:
    extracted = _GRAPH_CACHE.lookup(prefill_key)
    if extracted is None:
        return None
    decode = {anchor: _GRAPH_CACHE.lookup(key) for anchor, key in decode_keys.items()}
    if any(graph is None for graph in decode.values()):
        return None
    return extracted, decode


def extract_request_graphs(snapshot: dict, workload: str, batch: int, seq_len: int, anchors: list[int]) -> ExtractedRequest:
    """Prefill + Decode graphs for one request.

    Only a complete, validated set (Prefill and every Decode anchor) is
    registered in the cache, and only after all of them succeeded; a failure
    is raised to this request only and is not cached, so the next request
    retries. Extraction runs under eg.EXPORT_LOCK; the cache is checked again
    after acquiring it because a waiting request may already have built it."""
    fingerprint = eg.config_fingerprint(snapshot)
    prefill_key = _graph_key(fingerprint, workload, batch, seq_len, "prefill", 0)
    decode_keys = {anchor: _graph_key(fingerprint, workload, batch, seq_len, "decode", anchor) for anchor in anchors}
    cached = _cached_request_graphs(prefill_key, decode_keys)
    if cached is None:
        with eg.EXPORT_LOCK:
            cached = _cached_request_graphs(prefill_key, decode_keys)
            if cached is None:
                extracted = _GRAPH_CACHE.lookup(prefill_key) or eg.extract_prefill(snapshot, workload, batch, seq_len)
                decode = {
                    anchor: _GRAPH_CACHE.lookup(key) or eg.extract_decode(extracted, anchor)
                    for anchor, key in decode_keys.items()
                }
                # everything extracted and validated -> register (complete objects only)
                _GRAPH_CACHE.put(prefill_key, extracted)
                for anchor, key in decode_keys.items():
                    _GRAPH_CACHE.put(key, decode[anchor])
                cached = (extracted, decode)
    extracted, decode = cached
    return ExtractedRequest(extracted, decode, fingerprint)


# --------------------------------------------------------------------------
# per-target phase prediction
# --------------------------------------------------------------------------
def _predict_phase(runtime_root, target, engine, graphs: ExtractedRequest, phase: eg.PhaseGraph, mode: str):
    key = (
        graphs.fingerprint, graphs.extracted.workload_type, graphs.extracted.batch, graphs.extracted.seq_len,
        phase.phase, phase.cache_len, engine, target, mode, "fp16", *runtime_versions().values(),
    )

    def run():
        if engine == "eager":
            router = _eager_router(runtime_root, target)
            with routing.eager_target_environment(runtime_root, target):
                both = routing.predict_eager_modes(
                    router, phase.graph_module, graphs.extracted.config, graphs.extracted.batch,
                    phase=phase.phase, seq_len=graphs.extracted.seq_len, cache_len=phase.cache_len,
                    prediction_modes=("median", "90th"), lifted_constants=phase.lifted_constants,
                    use_batch=EAGER_BATCH_ENABLED,
                )
            # median and P90 share the routed graph / feature rows; cache both
            for other_mode, other_key_mode in (("median", "median"), ("90th", "p90")):
                other_key = key[:8] + (other_key_mode,) + key[9:]
                if other_key != key and other_key not in _PHASE_CACHE:
                    _PHASE_CACHE.put(other_key, both[other_mode])
            return both["median" if mode == "median" else "90th"]
        router = _compiled_router(runtime_root, target)
        return routing.predict_compiled(
            router, phase.graph_module, "median" if mode == "median" else "p90",
            lifted_constants=phase.lifted_constants,
        )

    result = _PHASE_CACHE.get_or(key, run)
    unsupported = result.get("unsupported_operations") or []
    if unsupported:
        raise eg.GenerateGraphError("routing", f"{engine} unsupported operations at {phase.phase}:{phase.cache_len}: {unsupported}")
    if engine == "eager" and int(result.get("host_model_applied", 0)) != 1:
        raise eg.GenerateGraphError("routing", f"Generate Eager host model not applied for {target}")
    return result


def _interpolate(cache_len: int, anchors: list[tuple[int, float]]) -> float:
    # identical to bundle aggregate_generate_request_e2e_v35.interpolate
    from .aggregate_generate_request_e2e_v35 import interpolate

    return interpolate(cache_len, anchors)


def aggregate_request(prefill_ms, decode_anchor_ms, *, workload, batch, seq_len, max_new_tokens, hardware):
    """Bundle v35 aggregate() formula for one engine and one max_new_tokens;
    first decode cache length from the workload (Seq2Seq = 1)."""
    cache_range = decode_cache_range(workload, seq_len, max_new_tokens)
    anchors = sorted(decode_anchor_ms.items())
    decode_values = [] if cache_range is None else [
        _interpolate(length, anchors) for length in range(cache_range[0], cache_range[1] + 1)
    ]
    decode_ms = float(sum(decode_values))
    input_bytes = batch * 2 * seq_len * 8
    output_bytes = batch * max_new_tokens * 8
    h2d_ms = float(hardware["t_h2d_base"]) + input_bytes / (float(hardware["bw_h2d_GBs"]) * 1_000_000_000) * 1000
    d2h_ms = float(hardware["t_d2h_base"]) + output_bytes / (float(hardware["bw_d2h_GBs"]) * 1_000_000_000) * 1000
    sync_ms = float(hardware["t_sync"])
    generate_ms = float(prefill_ms) + decode_ms
    return {
        "prefill_ms": float(prefill_ms),
        "decode_ms": decode_ms,
        "decode_steps": max_new_tokens - 1,
        "kernel_and_host_generate_ms": generate_ms,
        "h2d_ms": h2d_ms,
        "d2h_ms": d2h_ms,
        "final_sync_ms": sync_ms,
        "predicted_request_inference_ms": generate_ms + h2d_ms + d2h_ms + sync_ms,
        "first_decode_cache_length": cache_range[0] if cache_range else None,
        "last_decode_cache_length": cache_range[1] if cache_range else None,
        "cache_anchors_used": [a for a, _ in anchors],
    }


def _hardware(runtime_root: Path, target: str) -> dict[str, Any]:
    return json.loads((runtime_root / "targets" / target / "hardware_profile.json").read_text(encoding="utf-8"))


def _validation_status(extracted: eg.ExtractedModel) -> tuple[str, dict]:
    from .architecture import validation_status

    layout = extracted.prefill.layout
    return validation_status(extracted.config, cache_tensors_per_layer=layout[0] if layout else None,
                             adaptations=extracted.adaptations)


def predict_target(runtime_root, target, engine, graphs: ExtractedRequest, inputs: dict, anchors: list[int]) -> dict:
    extracted = graphs.extracted
    phases = {}
    for mode in ("median", "p90"):
        prefill = _predict_phase(runtime_root, target, engine, graphs, extracted.prefill, mode)
        decode = {a: _predict_phase(runtime_root, target, engine, graphs, graphs.decode[a], mode) for a in anchors}
        phases[mode] = aggregate_request(
            prefill["scheduled_ms"], {a: r["scheduled_ms"] for a, r in decode.items()},
            workload=extracted.workload_type, batch=inputs["batch_size"], seq_len=inputs["seq_len"],
            max_new_tokens=inputs["max_new_tokens"], hardware=_hardware(runtime_root, target),
        )
        if mode == "median":
            prefill_detail, decode_detail = prefill, decode
    median = phases["median"]
    ridge = None
    if engine == "eager" and extracted.workload_type == eg.CAUSAL_WORKLOAD and inputs["max_new_tokens"] > 1:
        ridge = _decode_ridge(runtime_root, target, graphs, inputs, median)
        if ridge is not None:
            delta = ridge["corrected_decode_ms"] - median["decode_ms"]
            median = {**median, "decode_ms": ridge["corrected_decode_ms"],
                      "kernel_and_host_generate_ms": median["kernel_and_host_generate_ms"] + delta,
                      "predicted_request_inference_ms": median["predicted_request_inference_ms"] + delta}
            phases["p90"] = {**phases["p90"], "predicted_request_inference_ms":
                             phases["p90"]["predicted_request_inference_ms"] + delta}
    p90_calc = phases["p90"]["predicted_request_inference_ms"]
    median_ms = median["predicted_request_inference_ms"]
    status, signature = _validation_status(extracted)
    warnings = [P90_WARNING]
    if status != "validated":
        warnings.insert(0, EXPERIMENTAL_WARNING)
    if inputs.get("decoder_seq_len_ignored"):
        warnings.append(DECODER_SEQ_LEN_WARNING)
    return {
        "status": "ok",
        "target_instance": target,
        "engine_mode": engine,
        "mode": "generate",
        "prediction_scope": "generate_request_e2e",
        "prediction_complete": True,
        "generation_coverage": "prefill_and_decode",
        "decode_included": True,
        "max_new_tokens_applied": True,
        "architecture_validation_status": status,
        "validation_scope": VALIDATION_SCOPE,
        "architecture_signature": signature,
        "attention_implementation": ATTENTION_IMPLEMENTATION,
        "batch_size": inputs["batch_size"],
        "seq_len": inputs["seq_len"],
        "max_new_tokens": inputs["max_new_tokens"],
        "predicted_median_ms": median_ms,
        "raw_predicted_median_ms": median_ms,
        "decode_correction": ridge,
        "predicted_p90_ms": max(p90_calc, median_ms),
        "p90_status": P90_STATUS,
        # existing formula of predict_eager_runtime / predict_compiled_runtime,
        # applied to the Request E2E median
        "predicted_throughput_rps": inputs["batch_size"] / (median_ms / 1000.0),
        "official_estimate": "predicted_median_ms",
        "breakdown": {
            "device_resident_ms": median["kernel_and_host_generate_ms"],
            "prefill_ms": median["prefill_ms"],
            "decode_ms": median["decode_ms"],
            "h2d_ms": median["h2d_ms"],
            "d2h_ms": median["d2h_ms"],
            "final_sync_ms": median["final_sync_ms"],
            "request_e2e_terms": REQUEST_E2E_TERMS,
            "completion_wait": COMPLETION_WAIT,
            "decode_steps": median["decode_steps"],
            "first_decode_cache_length": median["first_decode_cache_length"],
            "last_decode_cache_length": median["last_decode_cache_length"],
            "cache_anchors_used": median["cache_anchors_used"],
            "p90_request_e2e_calculated_ms": p90_calc,
            "prefill_phase": _phase_summary(prefill_detail),
            "decode_anchor_phases": {str(a): _phase_summary(r) for a, r in decode_detail.items()},
        },
        "graph_extraction": {
            "method": "torch.export(strict=False) on meta/FakeTensor, use_cache=True",
            "wrapper": "model.forward",
            "graph_breaks": 0,  # torch.export yields one whole graph or raises
            "lm_head_module": extracted.lm_head_module,
            "num_logits_to_keep_applied": eg.supports_num_logits_to_keep(extracted.model),
            "lm_head_linear_nodes": {"prefill": extracted.prefill.lm_head_linear_nodes,
                                     **{f"decode@{a}": graphs.decode[a].lm_head_linear_nodes for a in anchors}},
            "prefill_graph_nodes": extracted.prefill.graph_node_count,
            "decode_graph_nodes": {str(a): graphs.decode[a].graph_node_count for a in anchors},
            "attempts": extracted.attempts,
        },
        "compiled_compatibility_adaptations": list(extracted.adaptations),
        "runtime_versions": runtime_versions(),
        "warnings": warnings,
    }


def _decode_ridge(runtime_root, target, graphs: ExtractedRequest, inputs: dict, median: dict) -> dict | None:
    """Decode Ridge (decode_ridge.py): corrected Decode time of a decoder-only Eager request, or None when the
    target has no Decode profile. Anchor graphs come from the same cache as the canonical ones."""
    corrector = decode_ridge.corrector_for(str(runtime_root), target)
    if corrector is None:
        return None
    extracted = graphs.extracted
    batch, seq_len, new = inputs["batch_size"], inputs["seq_len"], inputs["max_new_tokens"]
    anchors = decode_ridge.ridge_anchors(seq_len, new)
    corrected, ratios = [], []
    for anchor in anchors:
        phase = graphs.decode.get(anchor)
        if phase is None:
            key = _graph_key(graphs.fingerprint, extracted.workload_type, batch, seq_len, "decode", anchor)
            phase = _GRAPH_CACHE.lookup(key)
            if phase is None:
                with eg.EXPORT_LOCK:
                    phase = _GRAPH_CACHE.lookup(key) or eg.extract_decode(extracted, anchor)
                    _GRAPH_CACHE.put(key, phase)
        result = _predict_phase(runtime_root, target, "eager", graphs, phase, "median")
        features = decode_ridge.correction_features(
            extracted.config, batch, anchor, float(result["kernel_sum_ms"]),
            result["kernel_ms_by_family"], int(result["log_rows"]),
        )
        ratio = corrector.ratio(features)
        ratios.append(ratio)
        corrected.append((anchor, float(result["scheduled_ms"]) * ratio))
    decode_ms = float(sum(_interpolate(position, corrected) for position in range(seq_len, seq_len + new - 1)))
    return {
        "method": decode_ridge.METHOD,
        "applied": True,
        "training_models": sorted(decode_ridge.TRAINING_MODELS),
        "training_rows": corrector.n_rows,
        "anchors": anchors,
        "mean_correction_ratio": float(sum(ratios) / len(ratios)),
        "baseline_decode_ms": float(median["decode_ms"]),
        "corrected_decode_ms": decode_ms,
    }


def _phase_summary(result: dict) -> dict:
    keys = ("scheduled_ms", "kernel_sum_ms", "routed_nodes", "predicted_framework_host_ms",
            "external_kernel_count", "fusion_group_count")
    return {k: result[k] for k in keys if k in result}


# --------------------------------------------------------------------------
# fallback
# --------------------------------------------------------------------------
def prefill_request(request: dict[str, Any]) -> dict[str, Any]:
    params = {k: v for k, v in (request.get("params") or {}).items() if k not in {"mode", "max_new_tokens"}}
    return {**request, "params": params}


def fallback_result(prefill_result: dict, *, target: str, reason: dict, warning: str) -> dict:
    result = dict(prefill_result)
    result.update(
        {
            "target_instance": target,
            "mode": "generate",
            "prediction_scope": "generate_prefill_fallback",
            # diagnostic only: not a Generate Request E2E prediction, so the
            # service never uses it for recommendation / cost / throughput / SLO
            "prediction_complete": False,
            "prediction_incomplete_reason": reason,
            "generation_coverage": "prefill_only",
            "decode_included": False,
            "max_new_tokens_applied": False,
            "generate_fallback_reason": reason,
            "runtime_versions": runtime_versions(),
        }
    )
    result["warnings"] = [warning, *list(prefill_result.get("warnings") or [])]
    return result


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def predict_generate_targets(
    request: dict[str, Any],
    targets: Iterable[str],
    *,
    engine_mode: str,
    runtime_root: Path,
    prefill_predict: Callable[[dict, str, str], dict],
) -> list[dict[str, Any]]:
    """One result per target. Raises GenerateInputError for 4xx inputs.

    prefill_predict(request, target, engine_mode) is the caller's existing
    Prefill predictor (used only for the explicit fallback)."""
    runtime_root = Path(runtime_root).resolve()
    inputs = resolve_generate_inputs(request)
    workload = request["type"]
    snapshot = request.get("model_config") or {}
    anchors = validation_anchors(workload, decode_cache_range(workload, inputs["seq_len"], inputs["max_new_tokens"]))
    targets = list(dict.fromkeys(targets))

    graphs = None
    graph_error: eg.GenerateGraphError | None = None
    try:
        config = eg.build_config(snapshot)
        check_position_limits(config, workload, inputs["seq_len"], inputs["max_new_tokens"])
        graphs = extract_request_graphs(snapshot, workload, inputs["batch_size"], inputs["seq_len"], anchors)
    except eg.GenerateGraphError as exc:
        graph_error = exc

    results = []
    for target in targets:
        reason = None
        warning = FALLBACK_WARNING
        target_status = None
        if not has_generate_artifacts(runtime_root, target):
            reason = {"stage": "target", "message": f"{target} has no validated forward-graph Generate artifacts"}
            warning = GR6_STYLE_WARNING.format(target=target)
            target_status = PENDING_TARGET_STATUS
        elif graph_error is not None:
            reason = {"stage": graph_error.stage, "message": graph_error.message, "attempts": graph_error.attempts}
        else:
            try:
                validate_generate_target(runtime_root, target)
                results.append(predict_target(runtime_root, target, engine_mode, graphs, inputs, anchors))
                continue
            except eg.GenerateGraphError as exc:
                reason = {"stage": exc.stage, "message": exc.message}
                warning = ROUTING_FALLBACK_WARNING if exc.stage == "routing" else FALLBACK_WARNING
            except Exception as exc:  # noqa: BLE001 - routing failure -> explicit fallback
                reason = {"stage": "routing", "message": f"{type(exc).__name__}: {str(exc)[:400]}"}
                warning = ROUTING_FALLBACK_WARNING
        prefill = prefill_predict(prefill_request(request), target, engine_mode)
        result = fallback_result(prefill, target=target, reason=reason, warning=warning)
        if target_status:
            result["generate_target_status"] = target_status
        results.append(result)
    return results
