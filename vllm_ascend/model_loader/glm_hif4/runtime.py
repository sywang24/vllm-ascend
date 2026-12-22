# SPDX-License-Identifier: Apache-2.0
"""TP4 numerical evaluation on Ascend with HiF4-packed routed expert storage."""

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from contextlib import nullcontext
from contextvars import ContextVar
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu
from safetensors import safe_open
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

from vllm_ascend.worker.worker import NPUWorker

from .graph import full_decode_active
from .package import apply_package_environment, resolve_package
from .sweep import (
    EXPERT,
    INDEX,
    SweepIndexer,
    build_sweep_mxfp8_tables,
    dynamic_hif4,
    dynamic_mxfp8,
    is_native_kda,
    native_kda_layers,
    scale_bytes,
)

COUNTS = Counter()
MXFP8_ACTIVATION_TABLES = None
SWEEP_PROFILE = False
FUSED_PREFILL = False


def use_final_profile():
    return os.environ.get("GLM_HIF4_FINAL_PROFILE") == "1"


def hif4_qdq(x):
    # On 950DT the fused reductions win on small A4 inputs but lose to
    # batched torch reductions at 2048x4096. Limit fusion to 1M elements.
    if (
        FUSED_PREFILL
        and x.dtype == torch.bfloat16
        and x.shape[-1] % 64 == 0
        and x.numel() <= 1024**2
        and not full_decode_active()
    ):
        from .sweep_fast import prefill_qdq

        COUNTS["fused_prefill_a4"] += 1
        return prefill_qdq(x)
    if (
        os.environ.get("GLM_HIF4_FUSED_A4") == "1"
        and x.dtype == torch.bfloat16
        and x.shape[-1] % 64 == 0
        and x.numel() <= 2 * 1024**2
        and full_decode_active()
    ):
        from .fast_ops import activation_qdq

        return activation_qdq(x)
    if not x.numel():
        return x
    width = x.shape[-1]
    pad = (-width) % 64
    padded = F.pad(x, (0, pad)) if pad else x
    return dynamic_hif4(padded)[..., :width]


def mxfp4_qdq(x):
    from msmodelslim.core.dtype_ops.mxfp4_ops import Mxfp4

    if not x.numel():
        return x
    q, scales = Mxfp4.quantize_dynamic_sym(x.float(), ste_clamp=False)
    return Mxfp4.dequantize_sym(q, scales).to(x.dtype)


def mxfp8_qdq(x):
    if FUSED_PREFILL and x.dtype == torch.bfloat16 and x.shape[-1] % 32 == 0 and not full_decode_active():
        from .sweep_fast import prefill_qdq

        COUNTS["fused_prefill_a8"] += 1
        return prefill_qdq(x, MXFP8_ACTIVATION_TABLES)
    if (
        MXFP8_ACTIVATION_TABLES is not None
        and x.dtype == torch.bfloat16
        and x.shape[-1] % 32 == 0
        and full_decode_active()
    ):
        from .fast_ops import activation_qdq

        return activation_qdq(x, mxfp8_tables=MXFP8_ACTIVATION_TABLES)
    if not x.numel():
        return x
    if SWEEP_PROFILE:
        return dynamic_mxfp8(x)
    from msmodelslim.core.dtype_ops.mxfp8_ops import Mxfp8

    # Inference only needs clamp's forward operation, which accepts scalar
    # limits without creating host tensors during ACL graph capture.
    q, scales = Mxfp8.quantize_dynamic_sym(x.float(), fmt="e4m3", ste_clamp=False)
    return Mxfp8.dequantize_sym(q, scales).to(x.dtype)


def unpack_hif4(payload, metadata, dtype=torch.bfloat16):
    # Only the non-coalesced legacy diagnostic path uses the old codec.
    from msmodelslim.core.dtype_ops.hifp4_ops import hif4_unpack

    return hif4_unpack(payload, metadata).to(dtype)


def _host_list(value):
    return value.detach().cpu().reshape(-1).tolist() if torch.is_tensor(value) else list(value)


def _stage_expert_tensors(layer, payload, scales, slot, device, resident, layout):
    """Stage one rank-local projection, always using exported W4 as the source."""
    if layout == "planes" and not resident:
        from .sweep_planes import load_planes

        packed, metadata = load_planes(payload, scales, device)
        COUNTS["planes_loaded_projections"] += 1
    else:
        packed = payload.to(device)
        metadata = scales.to(device)
    if resident:
        from .sweep_fast import unpack_u32

        e, n, k2 = packed.shape
        ids = torch.arange(e, dtype=torch.int32, device=device)
        counts = torch.ones(e, dtype=torch.int64, device=device)
        decoded = torch.empty((e, n, 2 * k2), dtype=torch.bfloat16, device=device)
        unpack_u32(packed, metadata, ids, counts, decoded)
        packed, metadata = decoded, None
        COUNTS["resident_decoded_bytes"] += decoded.numel() * decoded.element_size()
    elif layout == "raw_f":
        from .sweep_fast import recode_digits_

        recode_digits_(packed)
    if not resident:
        COUNTS["packed_expert_bytes"] += packed.numel() + metadata.numel()
    setattr(layer, slot + "_weight", torch.nn.Parameter(packed, requires_grad=False))
    layer.register_buffer("_hif_" + slot + "_scales", metadata, persistent=False)


def _load_experts(model, device, layer_stop, root, ascendv1=None, *, sweep=False):
    from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

    rank = get_tensor_model_parallel_rank()
    tp = get_tensor_model_parallel_world_size()
    diagnostic = os.environ.get("GLM_HIF4_DIAGNOSTIC") == "1"
    assert (diagnostic and layer_stop == 4 and tp in (1, 4)) or (not diagnostic and (tp, layer_stop) == (4, 45))
    layers = {}
    for module in model.modules():
        if isinstance(getattr(module, "quant_method", None), AscendUnquantizedFusedMoEMethod):
            layer_id = int(re.search(r"\.layers\.(\d+)\.", module.layer_name)[1])
            assert layer_id not in layers
            layers[layer_id] = module
    assert set(layers) == set(range(3, layer_stop))
    resident_layers = int(os.environ.get("GLM_HIF4_RESIDENT_LAYERS", "0")) if sweep else 0
    if not 0 <= resident_layers <= len(layers):
        raise ValueError(f"Invalid count of resident HiF4 layers {resident_layers}")
    layout = os.environ.get("GLM_HIF4_EXPERT_UNPACK_NK") if sweep else None

    legacy_higptq = False
    if ascendv1 is None:
        manifest = json.loads((root / "manifest.json").read_text())
        index = manifest["weight_map"]
        legacy_higptq = manifest.get("method") == "higptq_algorithm1_group64_paper_implementation"
    else:
        index = {name: "ascendv1" for name in ascendv1 if EXPERT.fullmatch(name)}
    if legacy_higptq:
        # The model's checkpoint fingerprint is checked in the loader before
        # layer shards are loaded. Also validate the actual bytes of each shard.
        layer_shards = {row["file"]: row for row in manifest["layers"].values()}
    by_shard = defaultdict(list)
    for name, shard in index.items():
        layer_id, expert, projection = EXPERT.fullmatch(name).groups()
        if int(layer_id) in layers:
            by_shard[shard].append((name, int(layer_id), int(expert), projection))
    expected_projections = len(layers) * 288 * 3
    planned_projections = sum(len(entries) for entries in by_shard.values())
    if planned_projections != expected_projections:
        raise ValueError(
            f"Expected {expected_projections} routed expert projections in the active layers, "
            f"found {planned_projections}"
        )

    # Stage one layer at a time so bulk host-to-NPU copies do not require
    # holding the entire packed checkpoint in each rank's host memory.
    by_layer = defaultdict(list)
    for shard, entries in by_shard.items():
        subsets = defaultdict(list)
        for entry in entries:
            subsets[entry[1]].append(entry)
        for layer_id, subset in subsets.items():
            by_layer[layer_id].append((shard, subset))
    for layer_id, layer in sorted(layers.items()):
        assert layer.w13_weight.is_meta and layer.w2_weight.is_meta
        experts, gate_up, hidden = layer.w13_weight.shape
        assert layer.w2_weight.shape == (experts, hidden, gate_up // 2)
        assert (experts, gate_up * tp, hidden) == (288, 4096, 4096)
        intermediate = gate_up // 2
        full_intermediate = intermediate * tp
        offset = rank * intermediate
        rows = slice(offset, offset + intermediate)
        down_bytes = slice(offset // 2, (offset + intermediate) // 2)
        down_scales = slice(offset // 64, (offset + intermediate) // 64)
        w13 = torch.empty(experts, gate_up, hidden // 2, dtype=torch.uint8, device="cpu")
        s13 = torch.empty(experts, gate_up, hidden // 64, 4, dtype=torch.uint8, device="cpu")
        w2 = torch.empty(experts, hidden, intermediate // 2, dtype=torch.uint8, device="cpu")
        s2 = torch.empty(experts, hidden, intermediate // 64, 4, dtype=torch.uint8, device="cpu")
        loaded = set()
        for shard, entries in by_layer[layer_id]:
            if legacy_higptq and (root / shard).stat().st_size != layer_shards[shard]["bytes"]:
                raise ValueError(f"Incomplete HiGPTQ expert shard {shard}")
            with safe_open(root / shard, framework="pt") if ascendv1 is None else nullcontext() as reader:
                if legacy_higptq and any(
                    reader.metadata().get(key) != manifest[key]
                    for key in ("method", "capture_sha256", "source_index_sha256")
                ):
                    raise ValueError(f"HiGPTQ expert shard provenance mismatch for {shard}")
                for name, _, expert, projection in entries:
                    assert (expert, projection) not in loaded
                    scale_name = name + "_scale"
                    if ascendv1 is None:
                        packed, scales = reader.get_tensor(name), reader.get_tensor(scale_name)
                    else:
                        packed = ascendv1[name].get_tensor(name)
                        scales = ascendv1[scale_name].get_tensor(scale_name)
                    rows_expected, cols_expected = (
                        (hidden, full_intermediate) if projection == "down" else (full_intermediate, hidden)
                    )
                    if sweep:
                        scales = scale_bytes(scales, rows_expected, cols_expected)
                    if (
                        packed.dtype != torch.uint8
                        or scales.dtype != torch.uint8
                        or packed.shape != (rows_expected, cols_expected // 2)
                        or scales.shape != (rows_expected, cols_expected // 64, 4)
                    ):
                        raise ValueError(f"Invalid HiF4 codes or scale layout for {name}")
                    if projection == "down":
                        w2[expert].copy_(packed[:, down_bytes])
                        s2[expert].copy_(scales[:, down_scales, :])
                    else:
                        start = 0 if projection == "gate" else intermediate
                        destination = slice(start, start + intermediate)
                        w13[expert, destination].copy_(packed[rows, :])
                        s13[expert, destination].copy_(scales[rows, :, :])
                    loaded.add((expert, projection))
        assert len(loaded) == experts * 3
        resident = layer_id < 3 + resident_layers
        _stage_expert_tensors(layer, w13, s13, "w13", device, resident, layout)
        _stage_expert_tensors(layer, w2, s2, "w2", device, resident, layout)
        if resident:
            COUNTS["resident_decoded_layers"] += 1
        COUNTS["packed_expert_matrices"] += len(loaded)
        if sweep:
            COUNTS["sweep_expert_matrices"] += len(loaded)
        elif legacy_higptq or ascendv1 is not None:
            COUNTS["higptq_expert_matrices"] += len(loaded)
        if (layer_id - 3) % 7 == 0 or layer_id == 44:
            print(f"GLM HiF4 TP rank {rank} loaded packed experts through layer {layer_id}", flush=True)


def _ascendv1_weight_name(name, tensors):
    if name in tensors:
        return name
    for branch in ("attn", "ffn"):
        prefix, marker, suffix = name.rpartition(f".hc_{branch}_")
        if marker and suffix in ("fn", "base", "scale"):
            return f"{prefix}.{branch}_hc.{suffix}"
    prefix, marker, suffix = name.rpartition(".self_attn.")
    if marker and suffix in ("A_log", "dt_bias", "f_a_proj.weight", "f_b_proj.weight"):
        return f"{prefix}.self_attn.forget_gate.{suffix}"
    return name


def iter_weights(model_config, model):
    artifacts = resolve_package(model_config.model)
    source = artifacts.source
    layer_stop = model_config.hf_text_config.num_hidden_layers
    index_bytes = (source / INDEX).read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    index_hash = hashlib.sha256(index_bytes).hexdigest()
    if artifacts.source_hash is not None and artifacts.source_hash != index_hash:
        raise ValueError("The original GLM checkpoint fingerprint differs from the export package")
    native_layers = native_kda_layers(model_config.hf_text_config.layer_types)
    if artifacts.stage == "hif4_sweep":
        from vllm_ascend.model_loader.hifp4.loader import open_ascendv1_checkpoint

        from .sweep import iter_non_experts, validate_checkpoint

        device = torch.device("npu", torch.npu.current_device())
        with open_ascendv1_checkpoint(artifacts.ascendv1) as (tags, tensors):
            validate_checkpoint(artifacts.ascendv1, tags, tensors, index, layer_stop, native_layers)
            _load_experts(model, device, layer_stop, artifacts.experts, ascendv1=tensors, sweep=True)
            mm = getattr(model_config, "multimodal_config", None)
            language_only = getattr(mm, "language_model_only", False)
            yield from iter_non_experts(tags, tensors, COUNTS, language_only=language_only)
        return

    from msmodelslim.model.glm_5_next.hif4.mxfp8_weights import (
        decode_weight,
        is_projection,
        load_manifest,
        source_groups,
    )
    from msmodelslim.model.glm_5_next.hif4.published_source import read_rows

    if artifacts.ascendv1 is not None:
        from vllm_ascend.model_loader.hifp4.loader import (
            open_ascendv1_checkpoint,
            read_glm_weight,
            validate_glm_checkpoint,
        )

        root = artifacts.ascendv1
        device = torch.device("npu", torch.npu.current_device())
        with open_ascendv1_checkpoint(root) as (tags, tensors):
            validate_glm_checkpoint(root, tags, tensors, index_bytes)
            _load_experts(model, device, layer_stop, artifacts.experts, ascendv1=tensors)
            for names in source_groups(index, layer_stop).values():
                for name in names:
                    stored_name = _ascendv1_weight_name(name, tensors)
                    if is_native_kda(name, native_layers) and tags.get(stored_name) != "FLOAT":
                        raise ValueError(f"KDA weight {stored_name} must retain its original precision")
                    tag, value = read_glm_weight(tags, tensors, stored_name)
                    if tag == "W8A8_MXFP8":
                        COUNTS["mxfp8_offline_weight_matrices"] += 1
                        COUNTS["mxfp8_weight_matrices"] += 1
                    yield name, value
        return

    expert_manifest = json.loads((artifacts.experts / "manifest.json").read_bytes())
    if expert_manifest.get("source_index_sha256") != index_hash:
        raise ValueError("Packed expert checkpoint fingerprint differs from the source model")
    manifest = load_manifest(index_bytes, artifacts.mxfp8)
    packed_index = manifest["weight_map"]
    by_shard = source_groups(index, layer_stop)
    device = torch.device("npu", torch.npu.current_device())
    _load_experts(model, device, layer_stop, artifacts.experts)
    loaded = set()
    for shard, names in by_shard.items():
        with safe_open(source / shard, framework="pt") as reader:
            shapes = {name: reader.get_slice(name).get_shape() for name in names}
            projections = {
                name for name in names if is_projection(name, shapes[name]) and not is_native_kda(name, native_layers)
            }
            if not projections:
                for name in names:
                    yield name, read_rows(reader, name)
                continue
            if any(packed_index.get(name) != shard for name in projections):
                raise ValueError(f"Missing offline MXFP8 projections for {shard}")
            path = artifacts.mxfp8 / shard
            if path.stat().st_size != manifest["shards"][shard]:
                raise ValueError(f"Incomplete offline MXFP8 shard {path}")
            with safe_open(path, framework="pt", device="cpu") as packed:
                metadata = packed.metadata()
                if any(metadata.get(key) != manifest[key] for key in ("codec", "source_index_sha256")):
                    raise ValueError(f"MXFP8 shard metadata mismatch in {path}")
                for name in names:
                    if name in projections:
                        weight = decode_weight(packed, name, shapes[name])
                        loaded.add(name)
                    else:
                        weight = read_rows(reader, name)
                    yield name, weight
    if layer_stop == 45 and loaded != {name for name in packed_index if not is_native_kda(name, native_layers)}:
        raise ValueError("Loaded MXFP8 projections differ from the offline manifest")
    COUNTS["mxfp8_weight_matrices"] += len(loaded)
    COUNTS["mxfp8_offline_weight_matrices"] += len(loaded)


def _grouped_matmul(inputs, x, packed, scales, *, fused=False, coalesced=False):
    ends = _host_list(inputs.group_list)
    if inputs.group_list_type == 1:
        counts = ends
    elif inputs.group_list_type == 0:
        counts = [end - start for start, end in zip([0] + ends, ends)]
    else:
        raise RuntimeError(f"Unexpected MoE group list type {inputs.group_list_type}")
    if len(counts) != packed.shape[0] or sum(counts) != x.shape[0] or min(counts) < 0:
        raise RuntimeError(f"Unexpected MoE grouping: {len(counts)} groups, {sum(counts)} rows, input {x.shape}")
    active = [(expert, count) for expert, count in enumerate(counts) if count]
    if not active:
        return x.new_empty((0, packed.shape[1]))
    x = hif4_qdq(x)
    outputs = []
    row = 0
    for start in range(0, len(active), 32):
        chunk = active[start : start + 32]
        ids, chunk_counts = zip(*chunk)
        selected = torch.tensor(ids, dtype=torch.int64, device=packed.device)
        groups = torch.tensor(chunk_counts, dtype=torch.int64, device=x.device)
        if coalesced:
            from .fast_ops import unpack_experts_coalesced

            weight = x.new_empty((len(chunk), packed.shape[-1] * 2, packed.shape[1]))
            unpack_experts_coalesced(packed, scales, selected, groups, weight, rows=32, columns=512)
        elif fused:
            from .fast_ops import unpack_experts

            weight = unpack_experts(packed, scales, selected, x.dtype)
        else:
            payload = packed.index_select(0, selected)
            metadata = scales.index_select(0, selected)
            weight = (
                unpack_hif4(
                    payload.flatten(0, 1),
                    metadata.flatten(0, 1),
                    dtype=x.dtype,
                )
                .reshape(len(chunk), packed.shape[1], -1)
                .transpose(1, 2)
                .contiguous()
            )
        length = sum(chunk_counts)
        outputs.append(
            torch_npu.npu_grouped_matmul(
                x=[x[row : row + length]],
                weight=[weight],
                split_item=2,
                group_list_type=1,
                group_type=0,
                group_list=groups,
            )[0]
        )
        row += length
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def _install_expert_simulation(calibration=None):
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod

    from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

    method = AscendUnquantizedFusedMoEMethod
    create_original = UnquantizedFusedMoEMethod.create_weights
    apply_original = method.apply
    fused = os.environ.get("GLM_HIF4_FAST_EXPERTS") == "1"
    coalesced = use_final_profile()
    expert_layout = os.environ.get("GLM_HIF4_EXPERT_UNPACK_NK")
    unpack_nk = expert_layout in ("1", "simt", "u32", "raw_f", "planes", "lut")
    if expert_layout == "u32":
        COUNTS["expert_unpack_u32"] = 1
    if expert_layout in ("raw_f", "planes"):
        if not SWEEP_PROFILE:
            raise ValueError(f"{expert_layout} requires Sweep profile")
        COUNTS[f"expert_unpack_{expert_layout}"] = 1
    if expert_layout == "lut":
        from .sweep_fast import build_pair_table, unpack_lookup

        lut_width = int(os.environ.get("GLM_HIF4_LUT_WIDTH", "1"))
        lut_tile = int(os.environ.get("GLM_HIF4_LUT_TILE", "2048"))
        lut_cores = int(os.environ.get("GLM_HIF4_LUT_CORES", "64"))
        lookup = build_pair_table(torch.device("npu", torch.npu.current_device()))
        COUNTS["expert_lut_width"] = lut_width
    pre_dispatch = SWEEP_PROFILE and os.environ.get("GLM_HIF4_A4_BEFORE_DISPATCH") == "1"
    prepared_layer = ContextVar("glm_hif4_a4_layer", default=None)
    prefill_device = SWEEP_PROFILE and (
        os.environ.get("GLM_HIF4_PREFILL_GMM") == "1" or expert_layout in ("raw_f", "planes") or pre_dispatch
    )
    scratch = {}

    def apply(self, layer, x, *args, **kwargs):
        # Router logits have already been computed. With router weighting on
        # output, unquantized dispatch only permutes and duplicates rows. A4
        # groups never cross row boundaries, so do each row's QDQ just once.
        if layer.apply_router_weight_on_input or x.shape[-1] % 64:
            return apply_original(self, layer, x, *args, **kwargs)
        qx = hif4_qdq(x)
        token = prepared_layer.set(layer)
        try:
            return apply_original(self, layer, qx, *args, **kwargs)
        finally:
            prepared_layer.reset(token)

    def grouped(inputs, x, packed, scales, *, prepared_x=False):
        if scales is None:
            # All 288 experts remain in dispatch order, including empty groups.
            # The cached numerics come only from the packed HiF4 checkpoint.
            assert packed.dtype == torch.bfloat16 and SWEEP_PROFILE
            if not x.shape[0]:
                return x.new_empty((0, packed.size(1)))
            counts = inputs.group_list
            if inputs.group_list_type == 0:
                counts = torch.cat((counts[:1], counts[1:] - counts[:-1]))
            elif inputs.group_list_type != 1:
                raise RuntimeError(f"Unsupported resident MoE group list type {inputs.group_list_type}")
            COUNTS["resident_decoded_gmm"] += 1
            return torch_npu.npu_grouped_matmul(
                x=[x if prepared_x else hif4_qdq(x)],
                weight=[packed.transpose(1, 2)],
                split_item=2,
                group_list_type=1,
                group_type=0,
                group_list=counts,
            )[0]
        capture = full_decode_active()
        if not capture and not prefill_device:
            return _grouped_matmul(inputs, x, packed, scales, fused=fused, coalesced=coalesced)
        from .fast_ops import unpack_experts_coalesced

        experts, outputs, half_width = packed.shape
        capacity = min(x.shape[0], experts)
        if not capacity:
            return x.new_empty((0, outputs))
        counts = inputs.group_list
        if inputs.group_list_type == 0:
            counts = torch.cat((counts[:1], counts[1:] - counts[:-1]))
        elif inputs.group_list_type != 1:
            raise RuntimeError(f"Unsupported decode MoE group list type {inputs.group_list_type}")
        ids = torch.arange(experts, device=x.device, dtype=torch.int32)
        if not capture:
            # Retain zero groups in dispatch order. One fixed-capacity kernel
            # per weight shape avoids specializing on variable prefill lengths.
            capacity = experts
            COUNTS["device_prefill_gmm"] += 1
        else:
            # Keep only active groups in the graph's bounded workspace.
            ids = (ids + (counts <= 0).to(torch.int32) * experts).sort().indices[:capacity]
            counts = counts.index_select(0, ids)
        weight = scratch[outputs, half_width][:capacity]
        if expert_layout == "lut":
            unpack_lookup(packed, scales, ids, counts, weight, lookup, width=lut_width, tile=lut_tile, cores=lut_cores)
            weight = weight.transpose(1, 2)
        elif expert_layout == "planes":
            from .sweep_planes import unpack_planes

            unpack_planes(packed, scales, ids, counts, weight)
            weight = weight.transpose(1, 2)
        elif expert_layout in ("u32", "raw_f"):
            from .sweep_fast import unpack_u32

            unpack_u32(packed, scales, ids, counts, weight, prepared=expert_layout == "raw_f")
            weight = weight.transpose(1, 2)
        elif expert_layout == "simt":
            from .fast_ops import unpack_experts_byte_pairs

            unpack_experts_byte_pairs(packed, scales, ids, counts, weight, tile=2048, mode="simt_only")
            weight = weight.transpose(1, 2)
        elif unpack_nk:
            rows, columns = (8, 1024) if half_width >= 512 else (32, 512)
            unpack_experts_coalesced(packed, scales, ids, counts, weight, rows=rows, columns=columns, output_nk=True)
            weight = weight.transpose(1, 2)
        else:
            unpack_experts_coalesced(packed, scales, ids, counts, weight, rows=32, columns=512)
        return torch_npu.npu_grouped_matmul(
            x=[x if prepared_x else hif4_qdq(x)],
            weight=[weight],
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=counts,
        )[0]

    def create(self, layer, *args, **kwargs):
        if self.moe.has_bias:
            raise ValueError("The GLM HiF4 path expects bias-free routed experts")
        with torch.device("meta"):
            return create_original(self, layer, *args, **kwargs)

    def process(self, layer):
        assert layer.w13_weight.device.type == layer.w2_weight.device.type == "npu"
        if layer._hif_w13_scales is None:
            assert SWEEP_PROFILE and layer._hif_w2_scales is None
            assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.bfloat16
            return
        assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.uint8
        if os.environ.get("GLM_HIF4_FULL_DECODE") == "1" or prefill_device:
            from vllm.config import get_current_vllm_config

            config = get_current_vllm_config()
            max_requests = max(config.compilation_config.decode_cudagraph_capture_request_sizes or [1])
            top_k = config.model_config.hf_text_config.num_experts_per_tok
            for packed in (layer.w13_weight, layer.w2_weight):
                experts, outputs, half_width = packed.shape
                if (outputs, half_width) not in scratch:
                    matrix_shape = (outputs, half_width * 2) if unpack_nk else (half_width * 2, outputs)
                    scratch[outputs, half_width] = torch.empty(
                        (experts if prefill_device else min(max_requests * top_k, experts), *matrix_shape),
                        device=packed.device,
                        dtype=config.model_config.dtype,
                    )

    def gmm1(self, inputs):
        layer = inputs.layer
        COUNTS["hif4_gmm1"] += 1
        if calibration is not None:
            calibration.observe(inputs, inputs.hidden_states, "gate_up")
        prepared_x = pre_dispatch and prepared_layer.get() is layer
        if prepared_x:
            COUNTS["routed_a4_before_dispatch"] += 1
        return grouped(inputs, inputs.hidden_states, layer.w13_weight, layer._hif_w13_scales, prepared_x=prepared_x)

    def gmm2(self, inputs, x, act_out_scale):
        layer = inputs.layer
        COUNTS["hif4_gmm2"] += 1
        if calibration is not None:
            calibration.observe(inputs, x, "down")
        return grouped(inputs, x, layer.w2_weight, layer._hif_w2_scales)

    # Ascend constructs weights with the upstream method before swapping in
    # its execution method on the completed routed-expert module.
    UnquantizedFusedMoEMethod.create_weights = create
    method.process_weights_after_loading = process
    if pre_dispatch:
        method.apply = apply
    method.apply_gmm1 = gmm1
    method.apply_gmm2 = gmm2


def _install_linears(native_layers):
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    from vllm_ascend.attention.indexer_kpool import Glm5NextKPoolIndexerBackend
    from vllm_ascend.attention.sfa_v1 import TRANSPOSE_BMM_MAX_SUPPORTED_DIM, AscendSFAImpl
    from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
    from vllm_ascend.ops.fused_moe.gate_linear import AscendGateLinear
    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

    keep_router_head = use_final_profile()

    for cls in (AscendUnquantizedLinearMethod, UnquantizedLinearMethod):
        apply_original = cls.apply

        def apply(self, layer, x, bias=None, _apply=apply_original):
            prefix = getattr(layer, "prefix", "")
            if keep_router_head and (isinstance(layer, GateLinear) or prefix.endswith(("lm_head", ".mlp.gate"))):
                return _apply(self, layer, x, bias)
            if is_native_kda(prefix, native_layers):
                COUNTS["native_kda_projection_calls"] += 1
                return _apply(self, layer, x, bias)
            COUNTS["mxfp8_linear_activations"] += 1
            if prefix.startswith("visual.") or ".visual." in prefix:
                COUNTS["mxfp8_visual_activations"] += 1
            if isinstance(layer, GateLinear):
                COUNTS["mxfp8_router_activations"] += 1
            return _apply(self, layer, mxfp8_qdq(x), bias)

        cls.apply = apply

    head_original = LogitsProcessor._apply_head
    indexer_original = Glm5NextKPoolIndexerBackend.forward
    v_up_original = AscendSFAImpl._v_up_proj
    gate_original = AscendGateLinear.forward
    prepare_router_original = AscendMoERunner._prepare_router_input
    router_logits_original = AscendMoERunner._compute_router_logits

    def gate(self, x):
        # The BF16 matmul with FP32 output bypasses the linear quantization hook.
        if x.dtype == self.weight.dtype == torch.bfloat16 and self.out_dtype == torch.float32 and self.bias is None:
            COUNTS["mxfp8_router_activations"] += 1
            x = mxfp8_qdq(x)
        return gate_original(self, x)

    def prepare_router_input(self, hidden_states, router_logits):
        x = prepare_router_original(self, hidden_states, router_logits)
        if hasattr(self.gate, "weight_fp32"):
            COUNTS["mxfp8_router_activations"] += 1
            x = mxfp8_qdq(x)
        return x

    def router_logits(self, hidden_states, logits):
        if hasattr(self.gate, "weight_fp32"):
            return self._apply_router_linear(self._prepare_router_input(hidden_states, logits))
        return router_logits_original(self, hidden_states, logits)

    def head(self, lm_head, hidden_states, embedding_bias):
        COUNTS["mxfp8_lm_head_activations"] += 1
        return head_original(self, lm_head, mxfp8_qdq(hidden_states), embedding_bias)

    def indexer(self, hidden_states, q_c, k_hidden_states, indexer_metadata, *args, **kwargs):
        COUNTS["mxfp8_indexer_activations"] += 1
        return indexer_original(
            self,
            mxfp8_qdq(hidden_states),
            q_c,
            k_hidden_states,
            indexer_metadata,
            *args,
            **kwargs,
        )

    def q_up(self, x):
        q_nope, q_pe = (
            self.q_proj(x)[0]
            .view(-1, self.local_num_heads, self.qk_head_dim)
            .split(
                [self.qk_nope_head_dim, self.qk_rope_head_dim],
                dim=-1,
            )
        )
        q_nope = mxfp8_qdq(q_nope)
        COUNTS["mxfp8_absorbed_k_activations"] += 1
        if hasattr(torch_npu, "npu_transpose_batchmatmul") and q_nope.shape[0] < TRANSPOSE_BMM_MAX_SUPPORTED_DIM:
            return torch_npu.npu_transpose_batchmatmul(
                q_nope,
                self.W_UK_T,
                perm_x1=(1, 0, 2),
                perm_x2=(0, 1, 2),
                perm_y=(1, 0, 2),
            ), q_pe
        return torch.bmm(q_nope.transpose(0, 1), self.W_UK_T).transpose(0, 1), q_pe

    def v_up(self, x):
        COUNTS["mxfp8_absorbed_v_activations"] += 1
        return v_up_original(self, mxfp8_qdq(x.reshape(-1, self.local_num_heads, self.kv_lora_rank)).view(x.shape))

    if not keep_router_head:
        LogitsProcessor._apply_head = head
        AscendGateLinear.forward = gate
        AscendMoERunner._prepare_router_input = prepare_router_input
        AscendMoERunner._compute_router_logits = router_logits
    Glm5NextKPoolIndexerBackend.forward = indexer
    AscendSFAImpl._q_proj_and_k_up_proj = q_up
    AscendSFAImpl._v_up_proj = v_up


def _keypool_reference(
    hidden,
    key_weight,
    gate_weight,
    ape,
    state,
    table,
    offsets,
    *,
    norm_weight,
    norm_bias,
    cu_seqlens,
    cmp_ratio,
    norm_eps,
    tail_qdq=mxfp4_qdq,
    pool_qdq=mxfp4_qdq,
    gate_qdq=mxfp4_qdq,
    observe=None,
):
    hidden = mxfp8_qdq(hidden)
    key = F.linear(hidden.to(key_weight.dtype), key_weight).float()
    gate = F.linear(hidden.to(gate_weight.dtype), gate_weight).float()
    if norm_weight is not None:
        key = F.layer_norm(
            key, (key.shape[-1],), norm_weight.float(), None if norm_bias is None else norm_bias.float(), norm_eps
        )
    head_dim = key.shape[-1]
    rows = torch.cat((tail_qdq(key), gate_qdq(gate)), dim=-1)
    starts, history_sizes = _host_list(cu_seqlens), _host_list(offsets)
    table = table.cpu().tolist()
    pooled = []
    for request, (begin, end) in enumerate(zip(starts, starts[1:])):
        if end == begin:
            continue
        retained = history_sizes[request]
        history, destination = table[request][:2]
        stream = torch.cat((state[history, :retained], rows[begin:end]), dim=0)
        complete, tail = divmod(stream.shape[0], cmp_ratio)
        if complete:
            batch = stream[: complete * cmp_ratio].reshape(complete, cmp_ratio, 2 * head_dim)
            values, scores = batch.split(head_dim, dim=-1)
            mixing = (scores + ape).softmax(dim=1)
            pooled.append((values * mixing).sum(dim=1))
            if observe is not None and retained == 0:
                raw_keys = key[begin : begin + complete * cmp_ratio].view(complete, cmp_ratio, head_dim)
                observe(end - 1, raw_keys, mixing)
        if tail:
            state[destination if complete else history, :tail].copy_(stream[-tail:])
            COUNTS["dsa_indexer_tail_rows"] += tail
    if not pooled:
        return hidden.new_empty((0, head_dim))
    pooled = pool_qdq(torch.cat(pooled, dim=0).to(hidden.dtype))
    COUNTS["dsa_indexer_pooled_rows"] += pooled.shape[0]
    return pooled


def _keypool_decode(
    hidden,
    key_weight,
    gate_weight,
    ape,
    state,
    table,
    offsets,
    *,
    norm_weight,
    norm_bias,
    cu_seqlens,
    cmp_ratio,
    norm_eps,
    tail_qdq=mxfp4_qdq,
    pool_qdq=mxfp4_qdq,
    gate_qdq=mxfp4_qdq,
):
    hidden = mxfp8_qdq(hidden)
    key = F.linear(hidden.to(key_weight.dtype), key_weight).float()
    gate = F.linear(hidden.to(gate_weight.dtype), gate_weight).float()
    if norm_weight is not None:
        key = F.layer_norm(
            key, (key.shape[-1],), norm_weight.float(), None if norm_bias is None else norm_bias.float(), norm_eps
        )
    rows = torch.cat((tail_qdq(key), gate_qdq(gate)), dim=-1)
    count = offsets.numel()
    assert rows.shape[0] == count and state.shape[0] == 1 + 2 * count
    columns = torch.arange(cmp_ratio, device=rows.device)
    history = state[1 : count + 1]
    window = torch.where((columns == offsets[:, None]).unsqueeze(-1), rows[:, None], history)
    history.copy_(window)
    values, scores = window.split(key.shape[-1], dim=-1)
    pooled = (values * (scores + ape).softmax(dim=1)).sum(dim=1)
    complete = (offsets == cmp_ratio - 1) & (cu_seqlens[1:] > cu_seqlens[:-1])
    order = torch.arange(count, dtype=torch.int32, device=rows.device)
    order = (order + (~complete).to(torch.int32) * count).sort().indices
    return pool_qdq(pooled.index_select(0, order).to(hidden.dtype))


def _install_caches(indexer=None):
    from vllm_ascend.attention.indexer_kpool import Glm5NextKPoolIndexerBackend
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, PreprocessType, SparseMLAMetadataState

    AscendSFAImpl._resolve_preprocess_type = lambda self, dtype: PreprocessType.NATIVE
    prepare_original = SparseMLAMetadataState.prepare
    native_dsa = None
    dsa_mode = os.environ.get("GLM_HIF4_NATIVE_DSA_FP4")
    if dsa_mode in ("1", "compact"):
        from .dsa_fp4 import NativeDsaFp4

        native_dsa = NativeDsaFp4(COUNTS, compact=dsa_mode == "compact")
        attention_original = AscendSFAImpl._execute_sparse_flash_attention_process

        def attention(
            self,
            ql_nope,
            q_pe,
            kv_cache,
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table=None,
        ):
            if self.qk_rope_head_dim == 0:
                return native_dsa.attend(ql_nope, kv_cache[0], topk_indices, attn_metadata, self.scale, block_table)
            return attention_original(
                self,
                ql_nope,
                q_pe,
                kv_cache,
                topk_indices,
                attn_metadata,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table=block_table,
            )

        AscendSFAImpl._execute_sparse_flash_attention_process = attention

    def prepare_mla(self, metadata):
        # The hybrid runner can round its block table up to a shared group
        # alignment beyond the cache builder's max-model-length calculation.
        # Eager execution can grow this scratch space to the actual table.
        incoming = metadata.block_table
        width = incoming.shape[1] // self.table_stride
        scratch = self.block_table_buffer
        if incoming.shape[0] > scratch.shape[0] or width > scratch.shape[1]:
            self.block_table_buffer = scratch.new_empty(
                (max(scratch.shape[0], incoming.shape[0]), max(scratch.shape[1], width)),
            )
        return prepare_original(self, metadata)

    def exec_kv(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata):
        target = kv_cache[0]
        if native_dsa is not None and self.qk_rope_head_dim == 0:
            return native_dsa.write(self, kv_no_split, target, slots, attn_metadata)
        assert self.qk_rope_head_dim == 0 and target.dtype == torch.bfloat16
        assert not (self.enable_sparse_sfa_c8 or self.enable_sparse_sfa_hif8)
        values = self.kv_a_layernorm(kv_no_split.reshape(-1, self.kv_lora_rank)).to(target.dtype)
        torch_npu.npu_scatter_nd_update_(
            target.view(-1, self.kv_lora_rank),
            slots[: values.shape[0]].reshape(-1, 1),
            mxfp4_qdq(values),
        )
        COUNTS["dsa_mla_cache_rows"] += values.shape[0]
        return None, None

    init_original = Glm5NextKPoolIndexerBackend._init_cann_ops

    def init(self):
        init_original(self)
        if indexer is not None:
            indexer.bind(self, _keypool_reference, _keypool_decode, full_decode_active)
            return

        def key_pool(*args, **kwargs):
            operation = _keypool_decode if full_decode_active() else _keypool_reference
            return operation(*args, **kwargs)

        self._key_pool = key_pool

    AscendSFAImpl._exec_kv_local = exec_kv
    SparseMLAMetadataState.prepare = prepare_mla
    Glm5NextKPoolIndexerBackend._init_cann_ops = init


class GlmBf16ProfileWorker(NPUWorker):
    """Count graph replays for the non-quantized four-layer timing control."""

    def load_model(self):
        from .graph import install_full_decode_counters

        install_full_decode_counters(COUNTS)
        super().load_model()

    def glm_hif4_coverage(self):
        return {"rank": self.rank, "peak_hbm_bytes": torch.npu.max_memory_allocated(), **COUNTS}


class GlmHiF4Worker(NPUWorker):
    indexer_calibration = None
    expert_calibration = None

    def load_model(self):
        from vllm.config import CUDAGraphMode

        from vllm_ascend.ascend_config import get_ascend_config

        global MXFP8_ACTIVATION_TABLES, SWEEP_PROFILE, FUSED_PREFILL

        artifacts = resolve_package(self.vllm_config.model_config.model, require_artifacts=True)
        apply_package_environment(artifacts)
        SWEEP_PROFILE = artifacts.stage == "hif4_sweep"
        FUSED_PREFILL = SWEEP_PROFILE and os.environ.get("GLM_HIF4_FAST_PREFILL") == "1"
        if self.vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY:
            os.environ["GLM_HIF4_FULL_DECODE"] = "1"
        if get_ascend_config().enable_fused_mc2:
            raise ValueError("GLM HiF4 requires enable_fused_mc2=False")
        if FUSED_PREFILL or (
            os.environ.get("GLM_HIF4_FUSED_A8") == "1" and os.environ.get("GLM_HIF4_FULL_DECODE") == "1"
        ):
            device = torch.device("npu", torch.npu.current_device())
            if SWEEP_PROFILE:
                MXFP8_ACTIVATION_TABLES = build_sweep_mxfp8_tables(device)
            else:
                from .fast_ops import build_mxfp8_activation_tables

                MXFP8_ACTIVATION_TABLES = build_mxfp8_activation_tables(device)
        _install_expert_simulation(self.expert_calibration)
        indexer = None
        native_layers = native_kda_layers(self.vllm_config.model_config.hf_text_config.layer_types)
        if SWEEP_PROFILE:
            if self.expert_calibration is not None or self.indexer_calibration is not None:
                raise ValueError("Sweep is calibration-free")
            if self.vllm_config.speculative_config is not None:
                raise ValueError("Sweep requires speculative decoding disabled")
            indexer = SweepIndexer(hif4_qdq, mxfp8_qdq, COUNTS)
            COUNTS["sweep_profile"] = 1
            COUNTS["indexer_cache_storage_bf16"] = 1
            COUNTS["mxfp8_compute_qdq"] = 1
            COUNTS["hif4_compute_qdq"] = 1
        elif use_final_profile():
            from .indexer_higptq import IndexerQDQ

            factors = os.environ.get("GLM_HIF4_INDEXER_FACTORS")
            indexer = IndexerQDQ(hif4_qdq, COUNTS, Path(factors) if factors else None, self.indexer_calibration)
        _install_linears(native_layers)
        _install_caches(indexer)
        if os.environ.get("GLM_HIF4_FULL_DECODE") == "1":
            from .graph import install_full_decode_counters

            install_full_decode_counters(COUNTS)
        elif os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH") == "1":
            from .graph import install_graph_boundaries

            install_graph_boundaries(COUNTS)
        super().load_model()
        print(f"GLM HiF4 rank {self.rank} setup {dict(COUNTS)}", flush=True)

    def glm_hif4_coverage(self):
        return {"rank": self.rank, "peak_hbm_bytes": torch.npu.max_memory_allocated(), **COUNTS}
