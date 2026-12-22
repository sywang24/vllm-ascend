# SPDX-License-Identifier: Apache-2.0
"""Lossless planar expert packing for 950DT. No checkpoint format change."""

import os

import torch
from vllm.triton_utils import tl, triton

# Both kernels must use the same immutable geometry for the lifetime of the worker.
_TUNED = os.getenv("GLM_HIF4_PLANES_2K") == "1"
_LANES, _GRID = (2048, 160) if _TUNED else (1024, 64)


@triton.jit
def _halfplane(W, M, pos):
    val = tl.load(W + pos).to(tl.uint32) & 65535
    sign = (val >> 3) & 0x1111
    mag = (val & 0x7777) ^ (sign * 7)
    digits = (mag + sign) ^ (sign << 3)
    m = tl.load(M + pos // 16).to(tl.uint32)
    d8 = (m >> (8 + (pos % 16) // 2)) & 1
    d4 = (m >> (16 + pos % 16)) & 1
    return digits, (m & 255) + ((d4 + d8) << 2)


@triton.jit
def _prepare(W, M, PACK, META, WORDS: tl.constexpr, LANES: tl.constexpr):
    for start in range(tl.program_id(0) * LANES, WORDS, tl.num_programs(0) * LANES):
        i = tl.arange(0, LANES)
        lo, a = _halfplane(W, M, start * 2 + i)
        hi, b = _halfplane(W, M, start * 2 + i + LANES)
        tl.store(PACK + start + i, (lo | (hi << 16)).to(tl.int32))
        tl.store(META + start + i, (a | (b << 8)).to(tl.int16))


def load_planes(payload, scales, device):
    """Convert CPU slices directly into the final NPU buffers for this TP rank."""
    assert payload.device.type == scales.device.type == "cpu"
    assert payload.dtype == scales.dtype == torch.uint8 and payload.is_contiguous() and scales.is_contiguous()
    e, n, k2 = payload.shape
    assert scales.shape == (e, n, k2 // 32, 4) and n * k2 % (4 * _LANES) == 0
    # Addition of two local exponents can increase E6M2 by eight codes.
    # Explicitly reject unrepresentable inputs. Never truncate or saturate.
    if int(scales[..., 0].max().item()) > 247:
        raise ValueError("planes requires base E6M2 codes <=247; use u32 to preserve the full range")
    digits = torch.empty((e, n, k2), dtype=torch.uint8, device=device)
    encoded = torch.empty((e, n, k2 // 2), dtype=torch.uint8, device=device)
    # At TP4 one 96-expert W13 slice holds 192+24 MiB. All dtype views
    # alias contiguous memory and the destination is written in place.
    for start in range(0, e, 96):
        sl = slice(start, start + 96)
        w = payload[sl].to(device)
        m = scales[sl].to(device)
        _prepare[(64,)](
            w.view(torch.int16),
            m.view(torch.int32),
            digits[sl].view(torch.int32),
            encoded[sl].view(torch.int16),
            w.numel() // 4,
            _LANES,
            compile_mode="simt_only",
        )
        del w, m
    return digits, encoded


@triton.jit
def _bf16x4(x, code):
    scale = ((code + 308) << 21).to(tl.float32, bitcast=True)
    v0 = ((x << 28).to(tl.int32) >> 28).to(tl.float32)
    v1 = ((x << 24).to(tl.int32) >> 28).to(tl.float32)
    v2 = ((x << 20).to(tl.int32) >> 28).to(tl.float32)
    v3 = ((x << 16).to(tl.int32) >> 28).to(tl.float32)
    a = ((v0 * scale).to(tl.uint32, bitcast=True) >> 16) | ((v1 * scale).to(tl.uint32, bitcast=True) & 0xFFFF0000)
    b = ((v2 * scale).to(tl.uint32, bitcast=True) >> 16) | ((v3 * scale).to(tl.uint32, bitcast=True) & 0xFFFF0000)
    return (a.to(tl.uint64) | (b.to(tl.uint64) << 32)).to(tl.int64)


@triton.jit
def _unpack(PACK, META, IDS, COUNTS, OUT, GROUPS: tl.constexpr, WORDS: tl.constexpr, LANES: tl.constexpr):
    tiles: tl.constexpr = WORDS // LANES
    for t in range(tl.program_id(0), GROUPS * tiles, tl.num_programs(0)):
        group = t // tiles
        if tl.load(COUNTS + group) > 0:
            expert = tl.load(IDS + group).to(tl.int32)
            start = (t % tiles) * LANES
            i = tl.arange(0, LANES)
            src = expert * WORDS + start + i
            dst = (group * WORDS + start) * 2 + i
            x = tl.load(PACK + src).to(tl.uint32)
            s = tl.load(META + src).to(tl.uint32)
            tl.store(OUT + dst, _bf16x4(x, s & 255))
            tl.store(OUT + dst + LANES, _bf16x4(x >> 16, (s >> 8) & 255))


def unpack_planes(digits, scales, ids, counts, out):
    """Recover the original contiguous BF16 N x K order using two planar stores."""
    words = digits.size(1) * digits.size(2) // 4
    assert words % _LANES == 0 and digits.numel() == scales.numel() * 2
    assert out.dtype == torch.bfloat16 and out.numel() == ids.numel() * words * 8
    _unpack[(_GRID,)](
        digits.view(torch.int32),
        scales.view(torch.int16),
        ids,
        counts,
        out.view(torch.int64),
        ids.numel(),
        words,
        _LANES,
        enable_fp_fusion=False,
    )
    return out
