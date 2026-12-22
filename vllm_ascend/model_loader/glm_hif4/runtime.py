# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash Sweep inference on four Ascend NPUs."""

from collections import Counter
from contextvars import ContextVar

import torch
import torch.nn.functional as F
import torch_npu
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.logger import logger

from vllm_ascend.model_loader.hifp4.loader import open_ascendv1_checkpoint
from vllm_ascend.worker.worker import NPUWorker

from .fast_ops import activation_qdq
from .package import DENSE_LAYERS, EXPERTS_PER_LAYER, NUM_LAYERS, resolve_package, uses_glm_fp4_layout
from .sweep import (
    SweepIndexer,
    build_sweep_mxfp8_tables,
    dynamic_hif4,
    dynamic_mxfp8,
    is_native_kda,
    iter_non_experts,
    native_kda_layers,
    scale_bytes,
    validate_checkpoint,
)
from .sweep_fast import prefill_qdq
from .sweep_planes import load_planes, unpack_planes

MXFP8_ACTIVATION_TABLES = None


def hif4_qdq(x):
    if not x.numel():
        return x
    # The fused reduction wins on small A4 inputs. Large prefill batches
    # are faster with batched reductions on 950DT.
    width = x.shape[-1]
    if x.dtype == torch.bfloat16 and width % 64 == 0:
        if torch.npu.is_current_stream_capturing():
            if x.numel() <= 2 * 1024**2:
                return activation_qdq(x)
        elif x.numel() <= 1024**2:
            return prefill_qdq(x)
    pad = (-width) % 64
    padded = F.pad(x, (0, pad)) if pad else x
    return dynamic_hif4(padded)[..., :width]


def mxfp8_qdq(x):
    if not x.numel():
        return x
    if x.dtype == torch.bfloat16 and x.shape[-1] % 32 == 0:
        if torch.npu.is_current_stream_capturing():
            return activation_qdq(x, mxfp8_tables=MXFP8_ACTIVATION_TABLES)
        return prefill_qdq(x, MXFP8_ACTIVATION_TABLES)
    return dynamic_mxfp8(x)


def _stage_expert_tensors(layer, payload, scales, slot, device, counts):
    packed, metadata = load_planes(payload, scales, device)
    counts["planes_loaded_projections"] += 1
    counts["packed_expert_bytes"] += packed.numel() + metadata.numel()
    setattr(layer, slot + "_weight", torch.nn.Parameter(packed, requires_grad=False))
    layer.register_buffer("_hif_" + slot + "_scales", metadata, persistent=False)


def _load_experts(model, device, tensors, counts):
    """Slice the packed expert matrices along the TP4 intermediate dimension."""
    from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

    rank = get_tensor_model_parallel_rank()
    tp = get_tensor_model_parallel_world_size()
    if tp != 4:
        raise ValueError("GLM HiF4 Sweep requires tensor parallel size 4")
    layers = {}
    for module in model.modules():
        if isinstance(getattr(module, "quant_method", None), AscendUnquantizedFusedMoEMethod):
            layer_id = int(module.layer_name.split(".layers.", 1)[1].split(".", 1)[0])
            if layer_id in layers:
                raise ValueError(f"Duplicate routed expert layer {layer_id}")
            layers[layer_id] = module
    if set(layers) != set(range(DENSE_LAYERS, NUM_LAYERS)):
        raise ValueError("Expected routed experts in layers 3 through 44")

    # The inventory check guarantees every gate/up/down key and its scale.
    # Stage one layer at a time to bound each worker's CPU memory usage.
    for layer_id, layer in sorted(layers.items()):
        assert layer.w13_weight.is_meta and layer.w2_weight.is_meta
        experts, gate_up, hidden = layer.w13_weight.shape
        assert layer.w2_weight.shape == (experts, hidden, gate_up // 2)
        assert (experts, gate_up * tp, hidden) == (EXPERTS_PER_LAYER, 4096, 4096)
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
        for expert in range(experts):
            for projection in ("gate", "up", "down"):
                name = f"model.language_model.layers.{layer_id}.mlp.experts.{expert}.{projection}_proj.weight"
                scale_name = name + "_scale"
                packed = tensors[name].get_tensor(name)
                scales = tensors[scale_name].get_tensor(scale_name)
                rows_expected, cols_expected = (
                    (hidden, full_intermediate) if projection == "down" else (full_intermediate, hidden)
                )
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
        _stage_expert_tensors(layer, w13, s13, "w13", device, counts)
        _stage_expert_tensors(layer, w2, s2, "w2", device, counts)
        counts["sweep_expert_matrices"] += experts * 3


def iter_weights(model_config, model):
    root, index = resolve_package(model_config)
    native_layers = native_kda_layers(model_config.hf_text_config.layer_types)
    device = torch.device("npu", torch.npu.current_device())
    counts = Counter()
    with open_ascendv1_checkpoint(root) as (tags, tensors):
        validate_checkpoint(root, tags, tensors, index, native_layers)
        _load_experts(model, device, tensors, counts)
        yield from iter_non_experts(tags, tensors, counts)
    logger.info("GLM HiF4 Sweep TP rank %d loaded %s", get_tensor_model_parallel_rank(), dict(counts))


def _install_experts():
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod

    from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

    method = AscendUnquantizedFusedMoEMethod
    create_original = UnquantizedFusedMoEMethod.create_weights
    apply_original = method.apply
    prepared_layer = ContextVar("glm_hif4_a4_layer", default=None)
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
        # V2 runs with runtime mode NONE during FULL_DECODE_ONLY graph capture.
        capture = torch.npu.is_current_stream_capturing()
        experts, outputs, half_width = packed.shape
        capacity = min(x.shape[0], experts)
        if not capacity:
            return x.new_empty((0, outputs))
        counts = inputs.group_list
        if inputs.group_list_type == 0:
            counts = torch.cat((counts[:1], counts[1:] - counts[:-1]))
        elif inputs.group_list_type != 1:
            raise RuntimeError(f"Unsupported MoE group list type {inputs.group_list_type}")
        ids = torch.arange(experts, device=x.device, dtype=torch.int32)
        if not capture:
            # Retain zero groups in dispatch order. One fixed-capacity kernel
            # per weight shape avoids specializing on variable prefill lengths.
            capacity = experts
        else:
            # Keep only active groups in the graph's bounded workspace.
            ids = (ids + (counts <= 0).to(torch.int32) * experts).sort().indices[:capacity]
            counts = counts.index_select(0, ids)
        weight = scratch[outputs, half_width][:capacity]
        unpack_planes(packed, scales, ids, counts, weight)
        return torch_npu.npu_grouped_matmul(
            x=[x if prepared_x else hif4_qdq(x)],
            weight=[weight.transpose(1, 2)],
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
        assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.uint8
        for packed in (layer.w13_weight, layer.w2_weight):
            experts, outputs, half_width = packed.shape
            if (outputs, half_width) not in scratch:
                scratch[outputs, half_width] = torch.empty(
                    (experts, outputs, half_width * 2), device=packed.device, dtype=torch.bfloat16
                )

    def gmm1(self, inputs):
        layer = inputs.layer
        prepared_x = prepared_layer.get() is layer
        return grouped(inputs, inputs.hidden_states, layer.w13_weight, layer._hif_w13_scales, prepared_x=prepared_x)

    def gmm2(self, inputs, x, act_out_scale):
        layer = inputs.layer
        return grouped(inputs, x, layer.w2_weight, layer._hif_w2_scales)

    # Ascend constructs weights with the upstream method before swapping in
    # its execution method on the completed routed-expert module.
    UnquantizedFusedMoEMethod.create_weights = create
    method.process_weights_after_loading = process
    method.apply = apply
    method.apply_gmm1 = gmm1
    method.apply_gmm2 = gmm2


def _install_linears(native_layers):
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_ascend.attention.indexer_kpool import Glm5NextKPoolIndexerBackend
    from vllm_ascend.attention.sfa_v1 import TRANSPOSE_BMM_MAX_SUPPORTED_DIM, AscendSFAImpl
    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

    for cls in (AscendUnquantizedLinearMethod, UnquantizedLinearMethod):
        apply_original = cls.apply

        def apply(self, layer, x, bias=None, _apply=apply_original):
            prefix = getattr(layer, "prefix", "")
            if (
                isinstance(layer, GateLinear)
                or prefix.endswith(("lm_head", ".mlp.gate"))
                or is_native_kda(prefix, native_layers)
            ):
                return _apply(self, layer, x, bias)
            return _apply(self, layer, mxfp8_qdq(x), bias)

        cls.apply = apply

    indexer_original = Glm5NextKPoolIndexerBackend.forward
    v_up_original = AscendSFAImpl._v_up_proj

    def indexer(self, hidden_states, q_c, k_hidden_states, indexer_metadata, *args, **kwargs):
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
        return v_up_original(self, mxfp8_qdq(x.reshape(-1, self.local_num_heads, self.kv_lora_rank)).view(x.shape))

    Glm5NextKPoolIndexerBackend.forward = indexer
    AscendSFAImpl._q_proj_and_k_up_proj = q_up
    AscendSFAImpl._v_up_proj = v_up


def _install_caches():
    from vllm_ascend.attention.indexer_kpool import Glm5NextKPoolIndexerBackend
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, PreprocessType, SparseMLAMetadataState

    from .dsa_fp4 import NativeDsaFp4

    AscendSFAImpl._resolve_preprocess_type = lambda self, dtype: PreprocessType.NATIVE
    prepare_original = SparseMLAMetadataState.prepare
    native_dsa = NativeDsaFp4()
    indexer = SweepIndexer(hif4_qdq, mxfp8_qdq)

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
        return native_dsa.attend(ql_nope, kv_cache[0], topk_indices, attn_metadata, self.scale, block_table)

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
        return native_dsa.write(self, kv_no_split, kv_cache[0], slots, attn_metadata)

    init_original = Glm5NextKPoolIndexerBackend._init_cann_ops

    def init(self):
        init_original(self)
        indexer.bind(self)

    AscendSFAImpl._execute_sparse_flash_attention_process = attention
    AscendSFAImpl._exec_kv_local = exec_kv
    SparseMLAMetadataState.prepare = prepare_mla
    Glm5NextKPoolIndexerBackend._init_cann_ops = init


class GlmHiF4Worker(NPUWorker):
    def load_model(self):
        from vllm.config import CUDAGraphMode

        from vllm_ascend.ascend_config import get_ascend_config

        global MXFP8_ACTIVATION_TABLES

        config = self.vllm_config
        if not uses_glm_fp4_layout(config):
            raise ValueError("GLM HiF4 Sweep requires the GLM-5.3-Flash packed NoPE cache layout")
        if get_ascend_config().enable_fused_mc2:
            raise ValueError("GLM HiF4 requires enable_fused_mc2=False")
        if config.speculative_config is not None:
            raise ValueError("Sweep requires speculative decoding disabled")
        if config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
            raise ValueError("GLM HiF4 Sweep requires FULL_DECODE_ONLY")
        device = torch.device("npu", torch.npu.current_device())
        MXFP8_ACTIVATION_TABLES = build_sweep_mxfp8_tables(device)
        _install_experts()
        _install_linears(native_kda_layers(config.model_config.hf_text_config.layer_types))
        _install_caches()
        super().load_model()
