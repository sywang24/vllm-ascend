# SPDX-License-Identifier: Apache-2.0
"""Check GLM Sweep checkpoint policy on CPU without installing the NPU stack."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Load only the CPU checkpoint policy without initializing the vLLM plugin.
_LOADER = Path(__file__).resolve().parents[3] / "vllm_ascend/model_loader"
with patch.object(sys, "path", [str(_LOADER), *sys.path]):
    from glm_hif4 import package, sweep


def synthetic_source(depth=24):
    source = {"lm_head.weight", "model.language_model.embed_tokens.weight"}
    for i in range(46):
        block = f"model.language_model.layers.{i}"
        if i < 3:
            experts = ["mlp"]
        else:
            source.add(f"{block}.mlp.gate.weight")
            experts = ["mlp.shared_experts"] + [f"mlp.experts.{j}" for j in range(288)]
        for expert in experts:
            for part in ("gate", "up", "down"):
                source.add(f"{block}.{expert}.{part}_proj.weight")
        if i % 4 != 3:
            for part in ("q", "k", "v", "o", "b", "f_a", "f_b", "g_a", "g_b"):
                source.add(f"{block}.self_attn.{part}_proj.weight")
        else:
            for part in (
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "o_proj",
                "indexer.wq_b",
                "indexer.weights_proj",
                "indexer.wk",
            ):
                source.add(f"{block}.self_attn.{part}.weight")
            source.add(f"{block}.self_attn.indexer.index_kpool_compress_gate")
    for i in range(depth):
        for part in ("attn.qkv", "attn.proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            source.add(f"model.visual.blocks.{i}.{part}.weight")
    for part in ("proj", "gate_proj", "up_proj", "down_proj"):
        source.add(f"model.visual.merger.{part}.weight")
    return source


class TestGlmHiF4Sweep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = synthetic_source()
        cls.kda = {i for i in range(45) if i % 4 != 3}
        cls.recipe = sweep.expected_recipe(cls.source, cls.kda)

    def test_full_recipe(self):
        recipe = self.recipe
        # Quantized matrices have a separate scale entry.
        self.assertEqual(Counter(recipe.values()), {"W4A4_HIFP4": 36288 * 2, "W8A8_MXFP8": 358 * 2, "FLOAT": 350})
        self.assertFalse(any(".layers.45." in key for key in recipe))
        self.assertEqual(recipe["model.language_model.layers.44.mlp.experts.287.down_proj.weight"], "W4A4_HIFP4")
        self.assertEqual(recipe["model.visual.blocks.23.attn.qkv.weight"], "W8A8_MXFP8")

    def test_kda_exclusion_only_applies_to_attention(self):
        self.assertTrue(sweep.is_native_kda("language_model.model.layers.4.self_attn.o_proj", self.kda))
        self.assertFalse(sweep.is_native_kda("language_model.model.layers.4.mlp.shared_experts.down_proj", self.kda))
        self.assertFalse(sweep.is_native_kda("language_model.model.layers.3.self_attn.indexer.wq_b", self.kda))

    def test_requires_full_vision_encoder(self):
        with self.assertRaisesRegex(ValueError, "visual encoder"):
            sweep.expected_recipe(synthetic_source(depth=23), self.kda)

    def test_full_export_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = root / "quant_model_weights.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": dict.fromkeys(self.recipe, "shard.safetensors")}))
            sweep.validate_checkpoint(root, self.recipe, self.recipe, self.source, self.kda)
            for name in (
                "lm_head.weight",
                "model.language_model.layers.3.mlp.gate.weight",
                "model.language_model.layers.3.self_attn.indexer.index_kpool_compress_gate",
                "model.language_model.layers.0.self_attn.o_proj.weight",
                "model.visual.merger.proj.weight",
            ):
                with self.subTest(name=name):
                    tags = self.recipe.copy()
                    tags[name] = "FLOAT" if self.recipe[name] != "FLOAT" else "W8A8_MXFP8"
                    with self.assertRaises(ValueError) as error:
                        sweep.validate_checkpoint(root, tags, self.recipe, self.source, self.kda)
                    self.assertIn(name, str(error.exception))


class TestSweepPackage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.config = SimpleNamespace(
            model=str(self.root),
            hf_text_config=SimpleNamespace(num_hidden_layers=45),
            multimodal_config=SimpleNamespace(language_model_only=False),
        )
        source = self.root / "source"
        source.mkdir()
        env = patch.dict(os.environ, GLM_HIF4_SOURCE_MODEL=str(source))
        env.start()
        self.addCleanup(env.stop)
        index = b'{"weight_map": {"lm_head.weight": "shard.safetensors"}}'
        (source / "model.safetensors.index.json").write_bytes(index)
        (self.root / "quant_model_weights.safetensors.index.json").write_bytes(index)
        (self.root / "quant_model_description.json").write_bytes(b"{}")
        self.audit = {
            "method": "hif4_sweep",
            "through": 44,
            "projections": 36288,
            "fallbacks": 0,
            "source_index_sha256": hashlib.sha256(index).hexdigest(),
            "index_sha256": hashlib.sha256(index).hexdigest(),
            "description_sha256": hashlib.sha256(b"{}").hexdigest(),
        }
        self.audit_file = self.root / "sweep-audit.json"

    def test_only_full_sweep(self):
        self.audit_file.write_text(json.dumps(self.audit))
        root, index = package.resolve_package(self.config)
        self.assertEqual(root, self.root)
        self.assertEqual(index, {"lm_head.weight": "shard.safetensors"})
        for updates in ({"method": "other"}, {"through": 3}, {"fallbacks": 1}, {"source_index_sha256": "bad"}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                self.audit_file.write_text(json.dumps(self.audit | updates))
                package.resolve_package(self.config)

    def test_reject_partial_and_language_only_configs(self):
        self.config.hf_text_config.num_hidden_layers = 4
        with self.assertRaisesRegex(ValueError, "45-layer"):
            package.resolve_package(self.config)
        self.config.hf_text_config.num_hidden_layers = 45
        self.config.multimodal_config.language_model_only = True
        with self.assertRaisesRegex(ValueError, "vision encoder"):
            package.resolve_package(self.config)

    def test_refuse_missing_or_mixed_audit(self):
        with self.assertRaises(FileNotFoundError):
            package.resolve_package(self.config)
        self.audit_file.write_text(json.dumps(self.audit))
        (self.root / "glm_hif4_manifest.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            package.resolve_package(self.config)


if __name__ == "__main__":
    unittest.main()
