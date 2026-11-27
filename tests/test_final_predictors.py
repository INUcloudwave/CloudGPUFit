"""Pure parts of the final VRAM predictor (vram_final/predict.py) and the Decode Ridge port."""
import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VramFinalTests(unittest.TestCase):
    def setUp(self):
        self.p = load("vram_final_predict", ROOT / "vram_final" / "predict.py")

    def test_case_mapping(self):
        llm = self.p.build_case({"model": "facebook/opt-125m", "workload_type": "decoder_llm", "batch_size": 8,
                                 "seq_len": 512, "max_new_tokens": 128, "dtype": "fp16"})
        self.assertEqual((llm["input_len"], llm["new_tokens"], llm["kind"]), (512, 128, "decoder_llm"))
        t5 = self.p.build_case({"model": "google-t5/t5-small", "workload_type": "text_encdec", "batch_size": 1,
                                "encoder_seq_len": 256, "decoder_seq_len": 64, "max_new_tokens": 128})
        self.assertEqual((t5["input_len"], t5["new_tokens"]), (256, 128))
        vis = self.p.build_case({"model": "m", "workload_type": "vision_cls", "batch_size": 4,
                                 "model_config": {"image_size": 384}})
        self.assertEqual(vis["resolution"], 384)

    def test_fp16_only_and_supported_kinds(self):
        with self.assertRaises(self.p.UserError):
            self.p.build_case({"model": "m", "workload_type": "decoder_llm", "seq_len": 8, "dtype": "fp32"})
        with self.assertRaises(self.p.UserError):
            self.p.build_case({"model": "m", "workload_type": "audio_encoder"})

    def test_vision_always_fp32_shadow(self):
        self.assertEqual(self.p.choose_mode({"kind": "vision_cls"}, "fp16_real")[0], "fp32_shadow")
        self.assertEqual(self.p.choose_mode({"kind": "decoder_llm"}, "fp32_shadow")[0], "fp32_shadow")

    def test_six_gpus_have_profiles_and_tables(self):
        profiles = json.loads((ROOT / "vram_final/data/gpu_profiles.json").read_text())["profiles"]
        self.assertEqual({v[0] for v in self.p.GPUS.values()}, {"g4dn", "g5", "g6", "g6e", "g7", "g7e"})
        for key, (_family, table) in self.p.GPUS.items():
            self.assertTrue(profiles[key]["verified"])
            self.assertGreater(len(self.p.load_cudnn_table(table)), 4000)

    def test_conv_model_stream(self):
        conv = {"input": [1, 3, 8, 8], "weight": [4, 3, 3, 3], "stride": [1, 1], "padding": [1, 1],
                "dilation": [1, 1], "groups": 1}
        tr = {"load": [], "ws_rel": 4,
              "act": [1, 1, 0, 1, 1], "size": [100, 50, 50, 200, 64], "aid": [1, 2, 2, 3, 4],
              "labels": {"layer": [0, 1, 1, 0, 0], "func": ["conv2d", "conv2d", "conv2d", "max_pool2d", "linear"],
                         "call": [1, 1, 1, 2, 3], "conv": {1: conv}}}
        key = self.p.conv_key(conv)
        st, wr, info = self.p.conv_model_stream(tr, {key: 4096})
        # conv library buffer (aid 2) dropped; conv ws, max_pool indices (4x) and cuBLASLt 1 MiB inserted
        self.assertEqual(st["size"], [100, 4096, 4096, 200, 800, 800, 64, 1 << 20, 1 << 20])
        self.assertEqual(st["act"], [1, 1, 0, 1, 1, 0, 1, 1, 0])
        self.assertEqual(wr, 6)
        self.assertEqual(info, {"conv_calls": 1, "conv_shapes_missing_in_table": 0})


class DecodeRidgeTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT / "orchestrator"))
        self.d = load("decode_ridge_test", ROOT / "orchestrator/eager_runtime/generate/decode_ridge.py")

    def test_anchors_match_validation_harness(self):
        self.assertEqual(self.d.ridge_anchors(128, 128), [128, 254])
        self.assertEqual(self.d.ridge_anchors(128, 512), [128, 256, 512, 638])
        self.assertEqual(self.d.ridge_anchors(256, 256), [256, 510])

    def test_profiles_for_six_targets(self):
        root = ROOT / "orchestrator/eager_runtime"
        for target in ("g4dn.xlarge", "g5.xlarge", "g6.xlarge", "g6e.xlarge", "g7.2xlarge", "g7e.2xlarge"):
            corrector = self.d.corrector_for(str(root), target)
            self.assertIsNotNone(corrector)
            self.assertEqual(corrector.n_rows, 60)       # gpt2 / qwen / tinyllama, 20 rows each
        self.assertIsNone(self.d.corrector_for(str(root), "gr6.4xlarge"))

    def test_corrector_reproduces_training_fit_shape(self):
        root = ROOT / "orchestrator/eager_runtime"
        c = self.d.corrector_for(str(root), "g6e.xlarge")
        rows = [json.loads(l) for l in (root / "targets/g6e.xlarge/decode_ridge/decode_profile_rows.jsonl").read_text().splitlines()]
        row = next(r for r in rows if r["model_key"] == "opt-125m")
        self.assertTrue(math.isfinite(c.ratio(row["features"])) and c.ratio(row["features"]) > 0)


if __name__ == "__main__":
    unittest.main()
