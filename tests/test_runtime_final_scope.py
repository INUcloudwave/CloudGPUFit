"""Runtime (latency) side of the final scope: Decode Ridge coverage, Request E2E terms,
Generate fallback exclusion, validated range, vision operation routing, lock/cache.

    python -m pytest -q tests/test_runtime_final_scope.py      (from the repository root)

Model configs are the offline presets of eager_runtime/compiled_models.py (no download).
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORCH = ROOT / "orchestrator"
ER = ORCH / "eager_runtime"
os.chdir(ORCH)
sys.path.insert(0, str(ORCH))

import eager_runtime  # noqa: E402,F401  (puts eager_runtime/ on sys.path)
import compiled_models  # noqa: E402
import recommendation  # noqa: E402
import runtime_adapter as ra  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from generate import decode_ridge  # noqa: E402
from generate import export_graph as eg  # noqa: E402
from generate import routing  # noqa: E402
from generate import service as gs  # noqa: E402

SIX = ("g4dn.xlarge", "g5.xlarge", "g6.xlarge", "g6e.xlarge", "g7.2xlarge", "g7e.2xlarge")
OPT = compiled_models.build_transformer_config("opt").to_dict()
T5 = compiled_models.build_transformer_config("t5").to_dict()


def opt_generate(batch=8, seq=128, new=128):
    return {"model": "facebook/opt-125m", "type": "decoder_llm", "dtype": "fp16", "batch_size": batch,
            "model_config_snapshot": OPT, "params": {"mode": "generate", "seq_len": seq, "max_new_tokens": new}}


def t5_generate(batch=8, seq=128, new=128):
    return {"model": "t5-small", "type": "text_encdec", "dtype": "fp16", "batch_size": batch,
            "model_config_snapshot": T5,
            "params": {"mode": "generate", "encoder_seq_len": seq, "decoder_seq_len": 1, "max_new_tokens": new}}


def predict(payload, target="g6.xlarge", engine="eager"):
    return ra.predict_candidate_runtimes(payload, [target], engine_mode=engine)["predictions"][0]


class DecodeRidgeCoverage(unittest.TestCase):
    def test_profiles_load_for_six_targets(self):
        for target in SIX:
            corrector = decode_ridge.corrector_for(str(ER), target)
            self.assertIsNotNone(corrector, target)
            self.assertEqual(corrector.n_rows, 60, target)  # gpt2 / qwen2.5 / tinyllama x 20
        self.assertIsNone(decode_ridge.corrector_for(str(ER), "gr6.4xlarge"))

    def test_g7_profiles_are_the_final_package_files(self):
        for target in ("g7.2xlarge", "g7e.2xlarge"):
            rows = [json.loads(l) for l in
                    (ER / "targets" / target / "decode_ridge/decode_profile_rows.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 80)
            self.assertTrue(all(r["status"] == "ok" for r in rows))
            self.assertEqual({r["model_key"] for r in rows}, {"gpt2", "qwen2.5-1.5b", "tinyllama-1.1b", "opt-125m"})

    def test_ridge_applied_to_decoder_only_eager_on_six_targets(self):
        for target in SIX:
            p = predict(opt_generate(), target)
            self.assertEqual(p["prediction_scope"], "generate_request_e2e", target)
            ridge = p.get("decode_correction")
            self.assertIsNotNone(ridge, target)
            self.assertTrue(ridge["applied"])
            self.assertEqual(ridge["training_rows"], 60)
            self.assertAlmostEqual(p["breakdown"]["decode_ms"], ridge["corrected_decode_ms"], places=9)
            self.assertNotAlmostEqual(ridge["corrected_decode_ms"], ridge["baseline_decode_ms"], places=3)

    def test_ridge_not_applied_to_compiled_or_encoder_decoder(self):
        for target in ("g6.xlarge", "g7.2xlarge"):
            self.assertIsNone(predict(opt_generate(), target, "compiled").get("decode_correction"), target)
            t5 = predict(t5_generate(), target, "eager")
            self.assertEqual(t5["prediction_scope"], "generate_request_e2e")
            self.assertIsNone(t5.get("decode_correction"), target)

    def test_ridge_not_applied_for_single_token(self):
        self.assertIsNone(predict(opt_generate(new=1)).get("decode_correction"))


class DecodeAnchors(unittest.TestCase):
    def test_anchors_never_beyond_last_cache_length(self):
        for workload in (eg.CAUSAL_WORKLOAD, eg.SEQ2SEQ_WORKLOAD):
            for seq in (1, 7, 128, 300, 512, 1024):
                for new in (1, 2, 64, 128, 512, 1024):
                    cache_range = gs.decode_cache_range(workload, seq, new)
                    anchors = gs.validation_anchors(workload, cache_range)
                    if cache_range is None:
                        self.assertEqual(anchors, [])
                        continue
                    first, last = cache_range
                    self.assertTrue(anchors and anchors[0] == first and anchors[-1] == last, (workload, seq, new))
                    self.assertTrue(all(first <= a <= last for a in anchors))
                    if workload == eg.CAUSAL_WORKLOAD and new > 1:
                        ridge = decode_ridge.ridge_anchors(seq, new)
                        self.assertTrue(all(first <= a <= last for a in ridge))

    def test_gpt2_position_limit_not_exported_beyond(self):
        cfg = {"model_type": "gpt2", "n_positions": 1024, "architectures": ["GPT2LMHeadModel"]}
        cache_range = gs.decode_cache_range(eg.CAUSAL_WORKLOAD, 512, 512)
        self.assertLessEqual(max(gs.validation_anchors(eg.CAUSAL_WORKLOAD, cache_range)), cfg["n_positions"])


class RequestE2ETerms(unittest.TestCase):
    HW = {"t_h2d_base": 0.002, "t_d2h_base": 0.0015, "bw_h2d_GBs": 13.0, "bw_d2h_GBs": 13.0, "t_sync": 0.004}

    def test_aggregate_counts_each_term_once(self):
        agg = gs.aggregate_request(5.0, {128: 2.0, 256: 3.0}, workload=eg.CAUSAL_WORKLOAD, batch=8, seq_len=128,
                                   max_new_tokens=129, hardware=self.HW)
        total = sum(agg[k] for k in gs.REQUEST_E2E_TERMS)
        self.assertAlmostEqual(agg["predicted_request_inference_ms"], total, places=12)
        # final sync = the synchronize call cost only; D2H = transfer only (no GPU wait inside)
        self.assertEqual(agg["final_sync_ms"], self.HW["t_sync"])
        expected_d2h = self.HW["t_d2h_base"] + 8 * 129 * 8 / (self.HW["bw_d2h_GBs"] * 1e9) * 1000
        self.assertAlmostEqual(agg["d2h_ms"], expected_d2h, places=12)
        # the GPU completion wait lives in the scheduled Prefill/Decode times only
        self.assertAlmostEqual(agg["kernel_and_host_generate_ms"], agg["prefill_ms"] + agg["decode_ms"], places=12)

    def test_response_fields_sum_to_median(self):
        for engine in ("eager", "compiled"):
            p = predict(opt_generate(), "g6.xlarge", engine)
            bd = p["breakdown"]
            self.assertEqual(list(bd["request_e2e_terms"]), list(gs.REQUEST_E2E_TERMS))
            self.assertEqual(bd["completion_wait"], "counted_once_in_scheduled_prefill_decode")
            self.assertAlmostEqual(sum(bd[k] for k in gs.REQUEST_E2E_TERMS), p["predicted_median_ms"], places=6)
            hw = json.loads((ER / "targets/g6.xlarge/hardware_profile.json").read_text())
            self.assertEqual(bd["final_sync_ms"], hw["t_sync"])
            self.assertLess(bd["final_sync_ms"] + bd["d2h_ms"], 0.1)  # microseconds, not a second wait


class GenerateFallbackExclusion(unittest.TestCase):
    def setUp(self):
        gs.clear_caches()

    def tearDown(self):
        gs.clear_caches()

    def _forced_failure(self, fn):
        original = eg.extract_prefill

        def fail(*args, **kwargs):
            raise eg.GenerateGraphError("prefill_export", "forced export failure (test)")

        eg.extract_prefill = fail
        try:
            return fn()
        finally:
            eg.extract_prefill = original

    def test_supported_request_has_no_fallback(self):
        for payload in (opt_generate(), t5_generate()):
            p = predict(payload)
            self.assertEqual(p["prediction_scope"], "generate_request_e2e")
            self.assertTrue(p["prediction_complete"])

    def test_forced_failure_is_diagnostic_only(self):
        res = self._forced_failure(lambda: ra.predict_candidate_runtimes(opt_generate(), ["g6.xlarge"]))
        p = res["predictions"][0]
        self.assertEqual(p["prediction_scope"], "generate_prefill_fallback")
        self.assertIs(p["prediction_complete"], False)
        self.assertEqual(p["prediction_incomplete_reason"]["stage"], "prefill_export")
        self.assertEqual(res["incomplete"], 1)

    def test_forced_failure_excluded_from_recommendation(self):
        curves = self._forced_failure(
            lambda: ra.predict_candidate_curves(opt_generate(batch=2), ["g6.xlarge", "g5.xlarge"], "eager"))
        for points in curves["curves"].values():
            self.assertTrue(points and all(p["status"] == "incomplete" for p in points))
            self.assertTrue(all("predicted_median_ms" not in p and "predicted_throughput_rps" not in p for p in points))
        candidates = [{"instance_type": t, "price_usd_per_hour": 1.0} for t in ("g6.xlarge", "g5.xlarge")]
        rec = recommendation.recommend(candidates, curves["curves"], {"max_latency_ms": None, "min_throughput_rps": 1.0},
                                       None, max_batch=2)
        self.assertTrue(all(r["status"] == "no_prediction" for r in rec["rows"]))
        self.assertTrue(all("Prefill-only fallback" in (r.get("reason") or "") for r in rec["rows"]))

    def test_recommendation_ignores_incomplete_points(self):
        points = [{"batch": 1, "status": "ok", "prediction_complete": False,
                   "predicted_p90_ms": 1.0, "predicted_throughput_rps": 1000.0}]
        self.assertEqual(recommendation.usable_points(points, 10.0, None), [])


class ValidatedRange(unittest.TestCase):
    def test_inside(self):
        self.assertEqual(ra.validated_range_status(opt_generate(8, 256, 256))["validation_status"],
                         "within_validated_range")
        vision = {"type": "vision_cls", "batch_size": 32, "params": {"resolution": 224},
                  "model_config_snapshot": {"model_type": "resnet"}}
        self.assertEqual(ra.validated_range_status(vision)["validation_status"], "within_validated_range")

    def test_outside(self):
        cases = [
            (opt_generate(8, 64, 128), "seq_len=64"),
            (opt_generate(8, 128, 1024), "max_new_tokens=1024"),
            (opt_generate(256, 128, 128), "batch_size=256"),
            ({"type": "vision_cls", "batch_size": 8, "params": {"resolution": 640},
              "model_config_snapshot": {"model_type": "resnet"}}, "resolution=640"),
            ({"type": "vision_cls", "batch_size": 8, "params": {"resolution": 256},
              "model_config_snapshot": {"model_type": "vit"}}, "resolution=256"),
            ({"type": "audio_encoder", "batch_size": 1, "params": {"audio_samples": 32000}}, "type=audio_encoder"),
        ]
        for payload, reason in cases:
            status = ra.validated_range_status(payload)
            self.assertEqual(status["validation_status"], "outside_validated_range", reason)
            self.assertTrue(any(r.startswith(reason) for r in status["outside_validated_range_reasons"]), reason)

    def test_response_metadata(self):
        p = predict(opt_generate(8, 128, 1000))
        self.assertEqual(p["validation_status"], "outside_validated_range")
        self.assertEqual(p["validated_range"]["batch_size"]["measured"], [1, 8, 16, 32, 128])
        self.assertTrue(any("outside the range" in w for w in p["warnings"]))
        self.assertEqual(predict(opt_generate())["validation_status"], "within_validated_range")


class PublicScope(unittest.TestCase):
    def test_audio_encoder_not_accepted_by_api(self):
        source = (ORCH / "main.py").read_text(encoding="utf-8")
        line = next(l for l in source.splitlines() if l.startswith("SUPPORTED_TYPES"))
        self.assertEqual(eval(line.split("=", 1)[1]), {"decoder_llm", "vision_cls", "text_encdec"})

    def test_prefill_scope(self):
        p = predict({**opt_generate(), "params": {"mode": "prefill", "seq_len": 128}})
        self.assertEqual(p["prediction_scope"], "first_token_logits")


class VisionOperationRouting(unittest.TestCase):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3)
            self.bn = nn.BatchNorm2d(8)
            self.act = nn.ReLU()
            self.drop = nn.Dropout(0.1)
            self.fc = nn.Linear(8 * 10 * 10, 4)

        def forward(self, x):
            x = self.act(self.bn(self.conv(x)))
            x = F.pad(x, (1, 1, 1, 1))
            x = self.drop(x)
            return self.fc(torch.flatten(x, 1))

    def test_eager_fx_path(self):
        import fxgraph_conv1d_v10 as v10

        gm = torch.fx.symbolic_trace(self.Net().eval())
        groups = v10.Conv1dContextFXGraphParser().extract_nodes(gm, torch.randn(2, 3, 10, 10), engine_mode="eager")
        ops = [(g["base_op"]["type"], g["base_op"].get("method")) for g in groups if "base_op" in g]
        types = [t for t, _ in ops]
        self.assertIn("BatchNorm2d", types)                       # Norm -> Reduction specialist
        self.assertIn(("MemoryCopy", "pad"), ops)                 # padding -> memory traffic
        self.assertFalse(any("Dropout" in t for t in types))      # inference dropout -> zero time
        import fxgraph_memory_v4 as mem
        self.assertEqual(mem.prediction_family("BatchNorm2d"), "reduction")
        self.assertEqual(mem.prediction_family("MemoryCopy"), "memory")

    def test_export_router(self):
        ep = torch.export.export(self.Net().eval(), (torch.randn(2, 3, 10, 10),), strict=False)
        gm = ep.module()
        groups, unsupported = routing.eager_groups(gm, None, 2)
        kinds = [g["base_op"]["type"] for g in groups]
        self.assertIn("Reduction", kinds)      # batch_norm
        self.assertIn("MemoryCopy", kinds)     # pad / constant_pad_nd
        self.assertNotIn("batch_norm", unsupported)
        self.assertNotIn("pad", unsupported)
        self.assertNotIn("constant_pad_nd", unsupported)
        self.assertFalse(any("dropout" in u for u in unsupported))


class ExportGraphFallback(unittest.TestCase):
    """Forward models the HF FX tracer refuses (MobileNetV2) go through
    torch.export(strict=False) on meta inputs, rewritten to the module graph."""

    def test_rewrite_keeps_module_routing(self):
        import export_fx_fallback as xf

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 8, 3)
                self.bn = nn.BatchNorm2d(8)
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
                self.drop = nn.Dropout(0.1)
                self.fc = nn.Linear(8, 4)

            def forward(self, x):
                x = F.pad(x, (0, 1, 0, 1))
                x = F.relu6(self.bn(self.conv(x)))
                return self.fc(self.drop(torch.flatten(self.pool(x), 1)))

        with torch.device("meta"):
            net = Net().eval()
        gm = xf.export_module_graph(net, torch.empty(2, 3, 9, 9, device="meta"))
        modules = dict(gm.named_modules())
        called = [type(modules[str(n.target)]).__name__ for n in gm.graph.nodes if n.op == "call_module"]
        self.assertEqual(called[:3], ["Conv2d", "BatchNorm2d", "AdaptiveAvgPool2d"])
        self.assertIn("Linear", called)
        functions = {n.target for n in gm.graph.nodes if n.op == "call_function"}
        self.assertIn(F.pad, functions)
        self.assertIn(F.relu6, functions)
        self.assertFalse(any("dropout" in str(t) for t in functions))

    def test_mobilenet_v2_predicts_on_every_validated_condition(self):
        from transformers import MobileNetV2Config

        cfg = MobileNetV2Config().to_dict()   # google/mobilenet_v2_1.0_224 architecture
        cfg["architectures"] = ["MobileNetV2ForImageClassification"]
        for engine, conditions in (("eager", [(1, 128), (8, 224), (32, 256), (128, 512)]), ("compiled", [(1, 128)])):
            for batch, resolution in conditions:
                payload = {"model": "google/mobilenet_v2_1.0_224", "type": "vision_cls", "dtype": "fp16",
                           "batch_size": batch, "model_config_snapshot": cfg, "params": {"resolution": resolution}}
                res = ra.predict_candidate_runtimes(payload, ["g6.xlarge", "g7.2xlarge"], engine_mode=engine)
                self.assertEqual(res["status"], "ok", (engine, batch, resolution, res.get("predictions")))
                self.assertEqual(res["incomplete"], 0)
                for p in res["predictions"]:
                    self.assertEqual(p["prediction_scope"], "classification_forward")
                    self.assertTrue(p["prediction_complete"])
                    self.assertGreater(p["predicted_median_ms"], 0)


class LockAndCache(unittest.TestCase):
    def test_concurrent_identical_requests_match_sequential(self):
        gs.clear_caches()
        want = predict(opt_generate(batch=4))["predicted_median_ms"]
        gs.clear_caches()
        out, barrier = [None] * 4, threading.Barrier(4)

        def work(i):
            barrier.wait()
            out[i] = predict(opt_generate(batch=4))

        threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertTrue(all(p["prediction_scope"] == "generate_request_e2e" for p in out))
        self.assertTrue(all(p["predicted_median_ms"] == want for p in out))
        self.assertIs(eg.EXPORT_LOCK, routing.TARGET_ENVIRONMENT_LOCK)

    def test_failure_not_cached(self):
        gs.clear_caches()
        original = eg.extract_decode

        def fail(*args, **kwargs):
            raise eg.GenerateGraphError("decode_export", "forced decode failure (test)")

        eg.extract_decode = fail
        try:
            p = predict(opt_generate(batch=4))
        finally:
            eg.extract_decode = original
        self.assertEqual(p["prediction_scope"], "generate_prefill_fallback")
        self.assertEqual(len(gs._GRAPH_CACHE), 0)
        self.assertEqual(predict(opt_generate(batch=4))["prediction_scope"], "generate_request_e2e")
        gs.clear_caches()


if __name__ == "__main__":
    unittest.main()
