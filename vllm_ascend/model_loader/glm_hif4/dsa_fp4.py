# SPDX-License-Identifier: Apache-2.0
"""A5 CANNBot DSL compressed-side adapter for GLM's uncompressed NoPE KV."""

import torch
import torch.nn.functional as F
from ops.mixed_quant_sparse_flash_mla import mixed_quant_sparse_flash_mla
from ops.mixed_quant_sparse_flash_mla_metadata import mixed_quant_sparse_flash_mla_metadata
from vllm.triton_utils import tl, triton

from .dsa_fp4_layout import FP4_ROW_BYTES

DIM = 512
KERNEL_HEADS = 64
FP4_GROUP_SIZE = 16
FP8_ROW_BYTES = 544


@triton.jit
def _scatter_rows(SOURCE, SLOTS, CACHE, PAGE: tl.constexpr, STRIDE: tl.constexpr, PAGES: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(SLOTS + row).to(tl.int64)
    columns = tl.arange(0, 512)
    if slot >= 0 and slot < PAGES * PAGE:
        values = tl.load(SOURCE + row * 320 + columns, columns < 320, other=0)
        tl.store(CACHE + slot // PAGE * STRIDE + slot % PAGE * 320 + columns, values, columns < 320)


def pack_nope_rows(kv):
    groups = kv.float().unflatten(-1, (DIM // FP4_GROUP_SIZE, FP4_GROUP_SIZE))
    amax = groups.abs().amax(dim=-1)
    scale = (amax / 6).clamp_min(torch.finfo(torch.bfloat16).tiny)
    scale = torch.where(amax == 0, 1.0, scale).bfloat16()
    magnitude = groups.abs() / scale.float().unsqueeze(-1)
    # Round to nearest E2M1, with ties rounded to the code with an even low bit.
    code = (
        (magnitude > 0.25).to(torch.uint8)
        + (magnitude >= 0.75)
        + (magnitude > 1.25)
        + (magnitude >= 1.75)
        + (magnitude > 2.5)
        + (magnitude >= 3.5)
        + (magnitude > 5.0)
    )
    code = (code | ((groups < 0).to(torch.uint8) << 3)).flatten(-2)
    payload = code[..., ::2] | (code[..., 1::2] << 4)
    return torch.cat((payload, scale.contiguous().view(torch.uint8)), dim=-1)


def cache_pages(target, block_size):
    """Use the packed byte view inside each diagnostic block's existing allocation."""
    if target.dtype == torch.uint8 and target.shape[-1] == FP4_ROW_BYTES:
        return target.view(-1, block_size, 1, FP4_ROW_BYTES)
    # The diagnostic runner still allocates BF16 capacity. The DSL gather
    # receives contiguous FP4 records with the original stride between pages.
    if target.dtype != torch.bfloat16 or target.shape[-1] != DIM:
        raise ValueError(f"Unexpected NoPE cache {target.dtype} {tuple(target.shape)}")
    storage = target.view(-1, block_size, 1, DIM).view(torch.uint8)
    return storage.as_strided(
        (storage.shape[0], block_size, 1, FP4_ROW_BYTES), (storage.stride(0), FP4_ROW_BYTES, FP4_ROW_BYTES, 1)
    )


class NativeDsaFp4:
    def __init__(self, counts, compact=False):
        self.counts = counts
        self.auxiliary = {}
        self.compact = compact

    def write(self, impl, kv_no_split, cache, slots, metadata):
        if self.compact and (cache.dtype != torch.uint8 or cache.shape[-1] != FP4_ROW_BYTES):
            raise RuntimeError(f"Expected packed GLM FP4 cache, got {cache.dtype} {tuple(cache.shape)}")
        packed = pack_nope_rows(impl.kv_a_layernorm(kv_no_split.reshape(-1, DIM)))
        pages = cache_pages(cache, metadata.block_size)
        if self.compact and not pages.is_contiguous():
            raise RuntimeError(f"GLM FP4 allocation has padded kernel pages {pages.stride()}")
        slots = slots.reshape(-1)[: packed.shape[0]].contiguous()
        if slots.numel() != packed.shape[0]:
            raise ValueError("NoPE input rows and cache slots differ")
        _scatter_rows[(packed.shape[0],)](packed, slots, pages, pages.shape[1], pages.stride(0), pages.shape[0])
        self.counts["dsa_mla_cache_rows"] += packed.shape[0]
        self.counts["dsa_native_fp4_cache_rows"] += packed.shape[0]
        self.counts["dsa_native_fp4_physical_bytes_per_token"] = pages.stride(0) // pages.shape[1]
        return None, None

    def constants(self, device):
        if device not in self.auxiliary:
            self.auxiliary[device] = (
                torch.zeros((1, 128, 1, FP8_ROW_BYTES), dtype=torch.uint8, device=device),
                torch.full((KERNEL_HEADS,), -1.0e30, dtype=torch.float32, device=device),
            )
        return self.auxiliary[device]

    def attend(self, query, cache, indices, metadata, scale, block_table):
        rows, heads, width = query.shape
        if not 0 < heads <= KERNEL_HEADS or width != DIM:
            raise ValueError(f"Unexpected NoPE query shape {tuple(query.shape)}")
        pages = cache_pages(cache, metadata.block_size)
        prefix = metadata.query_start_loc.to(torch.int32).clamp(max=rows).contiguous()
        table = metadata.block_table if block_table is None else block_table
        marker = torch.iinfo(torch.int32).max
        indices = indices[:rows]
        sorted_keys = torch.where(indices >= 0, indices, marker).sort(dim=-1).values
        lengths = (sorted_keys != marker).sum(dim=-1, dtype=torch.int32)
        if metadata.smla_valid_mask is not None:
            lengths = lengths.masked_fill(~metadata.smla_valid_mask[:rows], 0)
        selected = torch.where(sorted_keys == marker, 0, sorted_keys).contiguous()
        ori_lengths = torch.zeros_like(lengths)
        ori_indices = torch.zeros((rows, 1, 1), dtype=torch.int32, device=query.device)
        ori_table = torch.zeros((prefix.numel() - 1, 1), dtype=torch.int32, device=query.device)
        contents, sinks = self.constants(query.device)
        padded = F.pad(query, (0, 0, 0, KERNEL_HEADS - heads)).contiguous()
        output = torch.empty_like(padded)
        metadata_plan = mixed_quant_sparse_flash_mla_metadata(
            ori_lengths,
            lengths,
            cu_seqlens_q=prefix,
            num_heads_q=KERNEL_HEADS,
            num_heads_kv=1,
            head_dim=DIM,
            quant_mode=1,
            has_cmp_kv=True,
        )
        mixed_quant_sparse_flash_mla(
            padded,
            ori_kv=contents,
            cmp_kv=pages,
            ori_sparse_indices=ori_indices,
            cmp_sparse_indices=selected,
            ori_block_table=ori_table,
            cmp_block_table=table.contiguous(),
            cu_seqlens_q=prefix,
            ori_topk_length=ori_lengths,
            cmp_topk_length=lengths,
            sinks=sinks,
            metadata=metadata_plan,
            quant_mode=1,
            softmax_scale=scale,
            out=output,
            lse=torch.empty(0, dtype=torch.float32, device=query.device),
        )
        self.counts["dsa_native_fp4_attention_calls"] += 1
        return output[:, :heads].contiguous()
