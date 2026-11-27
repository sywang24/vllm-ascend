# SPDX-License-Identifier: Apache-2.0
"""Emulate the ModelSlim expert and projection formats and GQA A8/C4 on A5."""

from collections import Counter
from dataclasses import replace

import torch
from msmodelslim.core.dtype_ops.hifp4_ops import hif4_pack, hif4_unpack
from msmodelslim.core.dtype_ops.mxfp8_ops import Mxfp8


def _hifp4(x):
    return hif4_unpack(*hif4_pack(x)).to(x.dtype)


def _mxfp8(x):
    values, scales = Mxfp8.quantize_dynamic_sym(x.float())
    return Mxfp8.dequantize_sym(values, scales).to(x.dtype)


def _enable_gqa(attention, counts, index):
    impl = attention.impl

    def cache_write(module, args):
        # A5 stores BF16 cache tensors. Round K/V to HiFP4 before the existing
        # paged-cache write so historical tokens carry exactly the C4 error.
        query, key, value, *rest = args
        return query, _hifp4(key), _hifp4(value), *rest

    def forward(query, key, value, kv_cache, attn_metadata, output):
        start = 0
        for row, (end, length) in enumerate(zip(attn_metadata.actual_seq_lengths_q, attn_metadata.seq_lens_list)):
            size = end - start
            if not size:
                continue
            q = _mxfp8(query[start:end]).transpose(0, 1)
            if size == length and key is not None:
                k, v = key[start:end], value[start:end]
                counts[f"{index}.gqa_prefill"] += 1
            else:
                # Use the request's actual pages for decode and chunked prefill.
                k_cache, v_cache = kv_cache
                if impl.use_bnsd_kv_cache:
                    k_cache, v_cache = k_cache.transpose(1, 2), v_cache.transpose(1, 2)
                block = k_cache.shape[1]
                pages = attn_metadata.block_tables[row, : (length + block - 1) // block].long()
                k, v = (cache.index_select(0, pages).flatten(0, 1)[:length] for cache in (k_cache, v_cache))
                counts[f"{index}.gqa_history"] += 1
            repeat = impl.num_heads // impl.num_kv_heads
            k, v = (_mxfp8(t).transpose(0, 1).repeat_interleave(repeat, 0) for t in (k, v))
            scores = torch.bmm(q.float(), k.float().transpose(1, 2)) * impl.scale
            mask = torch.ones((size, length), device=q.device, dtype=torch.bool).triu(length - size + 1)
            # Round softmax probabilities before PV. ModelSlim pads partial
            # MXFP8 blocks along the sequence dimension and removes the padding.
            prob = torch.softmax(scores.masked_fill(mask, -torch.inf), dim=-1).to(query.dtype)
            output[start:end].copy_(torch.bmm(_mxfp8(prob), v).transpose(0, 1).reshape_as(output[start:end]))
            start = end
        return output

    attention.register_forward_pre_hook(cache_write)
    impl.forward_impl = forward


def _enable_experts(experts, counts, index):
    method = experts.routed_experts.quant_method
    first, second = method.apply_gmm1, method.apply_gmm2

    def gate_up(inputs):
        counts[f"{index}.expert_gate_up"] += 1
        return first(replace(inputs, hidden_states=_hifp4(inputs.hidden_states)))

    def down(inputs, hidden_states, act_out_scale):
        counts[f"{index}.expert_down"] += 1
        return second(inputs, _hifp4(hidden_states), act_out_scale)

    # The dispatcher's grouped matmuls bypass individual nn.Linear modules.
    # Quantize both inputs, including the intermediate after the gated SiLU.
    method.apply_gmm1, method.apply_gmm2 = gate_up, down


def enable_qdq(model):
    counts = Counter()

    def projection(name):
        def prehook(module, args):
            counts[name] += 1
            return _mxfp8(args[0]), *args[1:]

        return prehook

    for index, layer in enumerate(model.language_model.model.layers):
        _enable_experts(layer.mlp.experts, counts, index)
        shared = layer.mlp.shared_expert
        for name in ("gate_up_proj", "down_proj"):
            getattr(shared, name).register_forward_pre_hook(projection(f"{index}.shared_{name}"))
        if hasattr(layer, "self_attn"):
            attn = layer.self_attn
            names = ("qkv_proj", "o_proj")
            _enable_gqa(attn.attn, counts, index)
        else:
            attn = layer.linear_attn
            names = ("in_proj_qkvz", "in_proj_ba", "out_proj")
        for name in names:
            getattr(attn, name).register_forward_pre_hook(projection(f"{index}.{name}"))
    # Neither routing gate nor the language-model head is selected by the recipe.
    model.hifp4_counts = counts


class CoverageWorker:
    """Expose only integer execution counts to the offline verification example."""

    def hifp4_coverage(self):
        return dict(self.model_runner.get_model().hifp4_counts)
