# SPDX-License-Identifier: Apache-2.0
"""AscendV1 HiF4 Sweep contract for the GLM-5.3-Flash TP4 loader.

The block size is a property of each scheme. Mixed checkpoints can have a
single top-level group_size equal to the last scheme visited by the saver.
"""

import hashlib
import json
import re

INDEX = "model.safetensors.index.json"
EXPERT = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight")
_LAYER = re.compile(r"model\.language_model\.layers\.(\d+)\.")
_ATTENTION = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn(?:\.|$)")
_MLP = ("gate_proj", "up_proj", "down_proj")
_DSA = (
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "o_proj",
    "indexer.wq_b",
    "indexer.wk",
    "indexer.weights_proj",
)
_W4 = "W4A4_HIFP4"
_W8 = "W8A8_MXFP8"


def native_kda_layers(layer_types):
    return frozenset(i for i, kind in enumerate(layer_types) if kind == "linear_attention")


def is_native_kda(name, layers):
    match = _ATTENTION.search(name)
    return match is not None and int(match[1]) in layers


def expected_recipe(source, layer_stop, native_layers):
    """Build the policy from original checkpoint keys, independent of the exporter."""
    if layer_stop not in (4, 45):
        raise ValueError("Expected GLM diagnostic (4) or full model (45)")
    if {i for i in native_layers if i < layer_stop} != {i for i in range(layer_stop) if i % 4 != 3}:
        raise ValueError("Unexpected GLM KDA / DSA layout")
    expected = {}
    for name in source:
        match = _LAYER.match(name)
        if not match or int(match[1]) < layer_stop:
            expected[name] = "FLOAT"

    def require(name, tag):
        if name not in expected:
            raise ValueError(f"Missing projection in GLM source index: {name}")
        expected[name] = tag
        if tag != "FLOAT":
            expected[name + "_scale"] = tag

    require("lm_head.weight", "FLOAT")
    for i in range(layer_stop):
        prefix = f"model.language_model.layers.{i}"
        mlp = f"{prefix}.mlp"
        if i >= 3:
            require(mlp + ".gate.weight", "FLOAT")
            for expert in range(288):
                for part in _MLP:
                    require(f"{mlp}.experts.{expert}.{part}.weight", _W4)
            mlp += ".shared_experts"
        for part in _MLP:
            require(f"{mlp}.{part}.weight", _W8)
        if i not in native_layers:
            for part in _DSA:
                require(f"{prefix}.self_attn.{part}.weight", _W8)
            require(f"{prefix}.self_attn.indexer.index_kpool_compress_gate", _W8)

    blocks = {int(m[1]) for k in source if (m := re.match(r"model\.visual\.blocks\.(\d+)\.", k))}
    if not blocks or blocks != set(range(len(blocks))):
        raise ValueError("GLM Sweep requires a complete visual encoder")
    for i in blocks:
        for part in ("attn.qkv", "attn.proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            require(f"model.visual.blocks.{i}.{part}.weight", _W8)
    for part in ("proj", *_MLP):
        require(f"model.visual.merger.{part}.weight", _W8)
    return expected


def validate_checkpoint(root, tags, tensors, source, layer_stop, native_layers):
    audit = json.loads((root / "sweep-audit.json").read_bytes())
    description = (root / "quant_model_description.json").read_bytes()
    if (
        audit.get("method") != "hif4_sweep"
        or audit.get("through") != layer_stop - 1
        or audit.get("projections") != (layer_stop - 3) * 288 * 3
        or audit.get("fallbacks") != 0
        or audit.get("description_sha256") != hashlib.sha256(description).hexdigest()
    ):
        raise ValueError(f"Incomplete or mismatched Sweep export in {root}")
    weight_map = json.loads((root / "quant_model_weights.safetensors.index.json").read_bytes())["weight_map"]
    expected = expected_recipe(source, layer_stop, native_layers)
    for label, found in (("safetensors", tensors), ("index", weight_map)):
        if expected.keys() != found.keys():
            missing = min(expected.keys() - found.keys(), default=None)
            extra = min(found.keys() - expected.keys(), default=None)
            raise ValueError(f"Unexpected {label} inventory: missing={missing}, extra={extra}")
    for name, tag in expected.items():
        if tags.get(name) != tag:
            raise ValueError(f"Expected {tag} for {name}, received {tags.get(name)}")


def iter_non_experts(tags, tensors, counts, *, language_only):
    """Load visual blocks and text weights with their original HF names."""
    import torch

    from vllm_ascend.model_loader.hifp4.loader import decode_mxfp8_weight

    for name in sorted(tensors):
        if name.endswith("_scale") and tags[name] in (_W4, _W8):
            continue
        if EXPERT.fullmatch(name):
            continue
        visual = name.startswith("model.visual.")
        if visual and language_only:
            continue
        value = tensors[name].get_tensor(name)
        if tags[name] == _W8:
            key = name + "_scale"
            scale = tensors[key].get_tensor(key)
            if (
                value.dtype != torch.float8_e4m3fn
                or value.ndim != 2
                or value.shape[1] % 32
                or scale.dtype != torch.uint8
                or scale.shape != (value.shape[0], value.shape[1] // 32)
            ):
                raise ValueError(f"Invalid AscendV1 MXFP8 tensor layout for {name}")
            value = decode_mxfp8_weight(value, scale).bfloat16()
            counts["mxfp8_offline_weight_matrices"] += 1
            counts["mxfp8_weight_matrices"] += 1
            if visual:
                counts["mxfp8_visual_weight_matrices"] += 1
            if name.endswith(".index_kpool_compress_gate"):
                counts["mxfp8_keypool_gate_weight_matrices"] += 1
        elif tags[name] != "FLOAT":
            raise ValueError(f"Unexpected GLM tensor tag: {name} -> {tags[name]}")
        yield name, value


def scale_bytes(scales, rows, cols):
    """The FP32 field stores bits, including patterns that look like NaNs."""
    import torch

    if scales.dtype != torch.float32 or scales.shape != (rows, cols // 64):
        raise ValueError(f"Expected packed FP32 HiF4 scales [{rows}, {cols // 64}], got {scales.dtype} {scales.shape}")
    return scales.contiguous().view(torch.uint8).reshape(rows, cols // 64, 4)


def dynamic_hif4(x):
    """Forward-only equivalent to bd6d1358 hifx_quantization for aligned A4 inputs."""
    import torch

    blocks = x.float().reshape(-1, 8, 2, 4)
    peak4 = blocks.abs().amax(-1, keepdim=True)
    peak8 = peak4.amax(2, keepdim=True)
    peak64 = peak8.amax(1, keepdim=True)
    # 1/7 and the reciprocal of the E6M2 base are rounded through BF16.
    target = (peak64 * 0.142578125).bfloat16().float().clamp(2**-48, 49152)
    bits = target.contiguous().view(torch.int32)
    base = ((bits + 0xFFFFF + ((bits // (1 << 21)) % 2)) // (1 << 21) * (1 << 21)).view(torch.float32)
    inv = base.reciprocal().bfloat16().float()
    coarse = 1.0 + (peak8 * inv >= 4).float()
    factor = coarse * (1.0 + (peak4 * inv >= 2 * coarse).float())
    magnitude = torch.floor(blocks.abs() * inv * (4.0 / factor) + 0.5).clamp(max=7)
    return (blocks.sign() * magnitude * 0.25 * factor * base).reshape_as(x).to(x.dtype)


def _mxfp8_with_exponent(x, exponent):
    """Match the MXFP8 fake-linear rounding in bd6d1358 (ties away from zero)."""
    import torch

    scaled = torch.ldexp(x.abs(), -exponent)
    step = torch.exp2(torch.floor(torch.log2(scaled.clamp_min(2.0**-6))) - 3)
    codes = (torch.floor(scaled / step + 0.5) * step).clamp_max(448.0)
    return torch.ldexp(codes, exponent) * x.sign()


def dynamic_mxfp8(x):
    import torch

    width = x.shape[-1]
    pad = -width % 32
    padded = torch.nn.functional.pad(x, (0, pad)) if pad else x
    groups = padded.float().reshape(-1, 32)
    peak = groups.abs().amax(-1, keepdim=True)
    shared = (torch.floor(torch.log2(peak.clamp_min(2.0**-119))) - 8).int()
    return _mxfp8_with_exponent(groups, shared).reshape_as(padded)[..., :width].to(x.dtype)


def build_sweep_mxfp8_tables(device):
    """Two small BF16 lookup tables for the existing fused Triton activation kernel."""
    import torch

    raw = torch.arange(32768, dtype=torch.int32, device="cpu")
    shared = ((raw >> 7) - 8).clamp_min(0).to(torch.uint8)
    # Build on the CPU in doubles so even unused exponent/value combinations
    # (e.g. a maximum finite BF16 value paired with a scale of 2^-127) are safe.
    magnitudes = raw.short().view(torch.bfloat16).double().unsqueeze(0)
    table = torch.empty((256, 32768), dtype=torch.int16, device="cpu")
    for start in range(0, 256, 16):
        exponent = torch.arange(start - 127, start + 16 - 127, dtype=torch.int32, device="cpu")[:, None]
        restored = _mxfp8_with_exponent(magnitudes, exponent).bfloat16()
        table[start : start + 16].copy_(restored.view(torch.int16))
    return shared.to(device), table.to(device)


class SweepIndexer:
    """Keep native KeyPool and FP32 unfinished tails. QDQ Q and completed K only."""

    def __init__(self, hif4_qdq, mxfp8_qdq, counts):
        self.qdq = hif4_qdq
        self.mxfp8 = mxfp8_qdq
        self.counts = counts

    def bind(self, backend, *_):
        import torch

        forward_cann = backend._forward_cann
        key_pool = backend._key_pool

        def pool(hidden, *args, **kwargs):
            # CANN consumes the decoded wk and compression gate. Simulate the
            # dynamic MXFP8 input once, before the two fused linear projections.
            self.counts["mxfp8_keypool_activations"] += 1
            pooled = key_pool(self.mxfp8(hidden), *args, **kwargs)
            self.counts["indexer_c4_pool_rows"] += pooled.numel() // backend.head_dim
            return self.qdq(pooled)

        def forward(hidden, query, weights, cache, tail, *args, **kwargs):
            if cache.dtype != torch.bfloat16 or tail.dtype != torch.float32:
                raise TypeError("Sweep requires BF16 storage for HiF4-QDQ K, FP32 for the unfinished pool")
            if query is not None:
                self.counts["indexer_a4_queries"] += query.shape[0]
                query = self.qdq(query)
            return forward_cann(hidden, query, weights, cache, tail, *args, **kwargs)

        backend._key_pool = pool
        backend._forward_cann = forward
