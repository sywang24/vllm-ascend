# SPDX-License-Identifier: Apache-2.0
"""Load the Qwen3.5 MoE ModelSlim recipe on A5 for BF16 accuracy evaluation."""

import hashlib
import json
import re
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from safetensors import safe_open
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader


def validate_recipe(tags, layer_types, num_experts):
    """The eager hooks act on fused modules. Reject mixed tags within a fused projection."""

    def require(name, expected):
        if tags.get(name) != expected:
            raise ValueError(f"Expected {expected} for {name}, got {tags.get(name)}")

    require("lm_head.weight", "FLOAT")
    for index, kind in enumerate(layer_types):
        prefix = f"model.language_model.layers.{index}."
        for gate in ("gate", "shared_expert_gate"):
            require(f"{prefix}mlp.{gate}.weight", "FLOAT")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            require(f"{prefix}mlp.shared_expert.{proj}.weight", "W8A8_MXFP8")
            for expert in range(num_experts):
                require(f"{prefix}mlp.experts.{expert}.{proj}.weight", "W4A4_HIFP4")
        if kind == "full_attention":
            attention = "self_attn"
            names = ("q_proj", "k_proj", "v_proj", "o_proj")
        elif kind == "linear_attention":
            attention = "linear_attn"
            names = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
        else:
            raise ValueError(f"Unsupported Qwen3.5 layer type {kind}")
        for name in names:
            require(f"{prefix}{attention}.{name}.weight", "W8A8_MXFP8")


@contextmanager
def open_ascendv1_checkpoint(root):
    tags = json.loads((root / "quant_model_description.json").read_text())
    with ExitStack() as stack:
        tensors = {}
        for shard in sorted(root.glob("quant_model_weights*.safetensors")):
            reader = stack.enter_context(safe_open(shard, framework="pt", device="cpu"))
            for name in reader.keys():  # noqa: SIM118
                if name in tensors:
                    raise ValueError(f"Duplicate tensor {name} in {shard}")
                tensors[name] = reader
        if not tensors:
            raise ValueError(f"Expected AscendV1 weight shards in {root}")
        yield tags, tensors


def decode_mxfp8_weight(value, scale):
    groups = value.unflatten(-1, (-1, 32)).float()
    return torch.ldexp(groups, (scale.int() - 127).reshape(*groups.shape[:-1], 1)).reshape_as(value)


class HiFP4ModelLoader(DefaultModelLoader):
    def download_model(self, model_config):
        manifest = Path(model_config.model) / "quant_model_description.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"Expected a local ModelSlim checkpoint with {manifest}")

    def get_all_weights(self, model_config, model):
        # ModelSlim is optional for other loaders. Use its codec as the reference
        # for A5 emulation rather than maintaining a second HiFP4 implementation.
        from msmodelslim.core.dtype_ops.hifp4_ops import hif4_unpack

        self.counter_before_loading_weights = time.perf_counter()
        root = Path(model_config.model)
        cfg = model_config.hf_text_config
        with open_ascendv1_checkpoint(root) as (tags, tensors):
            validate_recipe(tags, cfg.layer_types, cfg.num_experts)
            if tags.get("model_quant_type") != "W4A4_HIFP4":
                raise ValueError(f"Expected a W4A4_HIFP4 AscendV1 checkpoint in {root}")
            # vLLM accepts individual expert projections by name. Only expand
            # one projection at a time, even if its scales live in another shard.
            for name in sorted(tensors):
                if name.endswith(".weight_scale"):
                    continue
                value = tensors[name].get_tensor(name)
                tag = tags[name]
                if tag == "FLOAT":
                    yield name, value
                    continue
                scale_name = name.removesuffix(".weight") + ".weight_scale"
                scale = tensors[scale_name].get_tensor(scale_name)
                if tag == "W4A4_HIFP4":
                    value = hif4_unpack(value, scale)
                elif tag == "W8A8_MXFP8":
                    value = decode_mxfp8_weight(value, scale)
                else:
                    raise ValueError(f"Unsupported ModelSlim format {tag} for {name}")
                yield name, value.bfloat16()

    def load_model(self, vllm_config, model_config, prefix=""):
        from .runtime import enable_qdq

        if model_config.hf_config.model_type != "qwen3_5_moe" or model_config.dtype != torch.bfloat16:
            raise ValueError("ascend_hifp4_bf16 supports Qwen3.5 MoE in bfloat16")
        parallel = vllm_config.parallel_config
        if not model_config.enforce_eager or parallel.world_size != 1 or parallel.data_parallel_size != 1:
            raise ValueError("HiFP4 accuracy emulation requires single-device eager execution")
        model = super().load_model(vllm_config, model_config, prefix)
        enable_qdq(model)
        return model


_GLM_EXPERT_WEIGHT = re.compile(
    r"model[.]language_model[.]layers[.](?:[3-9]|[1-3][0-9]|4[0-4])[.]mlp[.]experts[.][0-9]+[.]"
    r"(?:gate|up|down)_proj[.]weight"
)


def validate_glm_checkpoint(root, tags, tensors, source_index):
    from msmodelslim.model.glm_5_next.hif4.artifacts import validate_calibrated_mxfp8

    audit = json.loads((root / "higptq-replay-audit.json").read_text())
    if (
        audit.get("method") != "higptq"
        or audit.get("replay_activation") != "hifp4_qdq"
        or audit.get("projections") != 36288
        or audit.get("fallbacks") != 0
        or audit.get("source_index_sha256") != hashlib.sha256(source_index).hexdigest()
        or audit.get("description_sha256")
        != hashlib.sha256((root / "quant_model_description.json").read_bytes()).hexdigest()
    ):
        raise ValueError(f"Expected a complete GLM HiGPTQ AscendV1 export in {root}")
    expected = {"lm_head.weight": "FLOAT"}
    for layer in range(3, 45):
        prefix = f"model.language_model.layers.{layer}.mlp"
        expected[f"{prefix}.gate.weight"] = "FLOAT"
        for expert in range(288):
            for part in ("gate", "up", "down"):
                stem = f"{prefix}.experts.{expert}.{part}_proj"
                expected[stem + ".weight"] = "W4A4_HIFP4"
                expected[stem + ".weight_scale"] = "W4A4_HIFP4"
    for name, tag in expected.items():
        if tags.get(name) != tag or name not in tensors:
            raise ValueError(f"Expected {tag} tensor {name} in {root}")
    packed = {name for name, tag in tags.items() if tag == "W4A4_HIFP4" and _GLM_EXPERT_WEIGHT.fullmatch(name)}
    if len(packed) != 36288:
        raise ValueError(f"Expected 36288 HiF4 routed expert matrices, got {len(packed)}")
    validate_calibrated_mxfp8(tags, tensors)


def read_glm_weight(tags, tensors, name):
    stored_name = name
    if name.endswith(".index_kpool_compress_gate") and name not in tensors:
        stored_name = name + ".weight"
    if stored_name not in tensors:
        raise ValueError(f"GLM AscendV1 checkpoint lacks {name}")
    value = tensors[stored_name].get_tensor(stored_name)
    tag = tags.get(stored_name)
    if tag == "FLOAT":
        return tag, value
    if tag != "W8A8_MXFP8":
        raise ValueError(f"Unsupported GLM projection format {tag} for {stored_name}")
    scale_name = stored_name.removesuffix(".weight") + ".weight_scale"
    if scale_name not in tensors or tags.get(scale_name) != tag:
        raise ValueError(f"Missing MXFP8 scale for {stored_name}")
    scale = tensors[scale_name].get_tensor(scale_name)
    if (
        value.ndim != 2
        or value.shape[1] % 32
        or value.dtype != torch.float8_e4m3fn
        or scale.dtype != torch.uint8
        or scale.shape != (value.shape[0], value.shape[1] // 32)
    ):
        raise ValueError(f"Invalid MXFP8 codes or scale layout for {stored_name}")
    return tag, decode_mxfp8_weight(value, scale).bfloat16()
