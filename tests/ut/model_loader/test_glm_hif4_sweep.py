# SPDX-License-Identifier: Apache-2.0
"""Check GLM Sweep checkpoint policy on CPU without installing the NPU stack."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

# Import the standalone policy without initializing the vLLM plugin.
MODULE = Path(__file__).resolve().parents[3] / "vllm_ascend/model_loader/glm_hif4/sweep.py"
spec = importlib.util.spec_from_file_location("glm_hif4_sweep", MODULE)
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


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

    def test_full_recipe(self):
        recipe = sweep.expected_recipe(self.source, 45, self.kda)
        # Quantized matrices have a separate scale entry.
        self.assertEqual(Counter(recipe.values()), {"W4A4_HIFP4": 36288 * 2, "W8A8_MXFP8": 358 * 2, "FLOAT": 350})
        self.assertFalse(any(".layers.45." in key for key in recipe))
        self.assertEqual(recipe["model.language_model.layers.44.mlp.experts.287.down_proj.weight"], "W4A4_HIFP4")
        self.assertEqual(recipe["model.visual.blocks.23.attn.qkv.weight"], "W8A8_MXFP8")

    def test_kda_exclusion_only_applies_to_attention(self):
        self.assertTrue(sweep.is_native_kda("language_model.model.layers.4.self_attn.o_proj", self.kda))
        self.assertFalse(sweep.is_native_kda("language_model.model.layers.4.mlp.shared_experts.down_proj", self.kda))
        self.assertFalse(sweep.is_native_kda("language_model.model.layers.3.self_attn.indexer.wq_b", self.kda))

    def test_diagnostic_export_policy(self):
        recipe = sweep.expected_recipe(self.source, 4, self.kda)
        self.assertEqual(Counter(recipe.values()), {"W4A4_HIFP4": 864 * 2, "W8A8_MXFP8": 145 * 2, "FLOAT": 30})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = root / "quant_model_weights.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": dict.fromkeys(recipe, "shard.safetensors")}))
            self.write_description(root, recipe)
            sweep.validate_checkpoint(root, recipe, recipe, self.source, 4, self.kda)
            for name in (
                "lm_head.weight",
                "model.language_model.layers.3.mlp.gate.weight",
                "model.language_model.layers.3.self_attn.indexer.index_kpool_compress_gate",
                "model.language_model.layers.0.self_attn.o_proj.weight",
                "model.visual.merger.proj.weight",
            ):
                with self.subTest(name=name):
                    tags = recipe.copy()
                    tags[name] = "FLOAT" if recipe[name] != "FLOAT" else "W8A8_MXFP8"
                    self.write_description(root, tags)
                    with self.assertRaises(ValueError) as error:
                        sweep.validate_checkpoint(root, tags, recipe, self.source, 4, self.kda)
                    self.assertIn(name, str(error.exception))

    @staticmethod
    def write_description(root, tags):
        description = json.dumps(tags).encode()
        (root / "quant_model_description.json").write_bytes(description)
        audit = {
            "method": "hif4_sweep",
            "through": 3,
            "projections": 864,
            "fallbacks": 0,
            "description_sha256": hashlib.sha256(description).hexdigest(),
        }
        (root / "sweep-audit.json").write_text(json.dumps(audit))


if __name__ == "__main__":
    unittest.main()
