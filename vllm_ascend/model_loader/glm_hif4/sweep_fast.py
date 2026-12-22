# SPDX-License-Identifier: Apache-2.0
"""Optional exact HiF4 unpack and eager A4/A8 kernels for Ascend 950."""

import torch
from vllm.triton_utils import tl, triton

from .fast_ops import _mxfp8_qdq32, _qdq64


@triton.jit
def _recode_digits(PACK, WORDS: tl.constexpr, TILE: tl.constexpr):
    for start in range(tl.program_id(0) * TILE, WORDS, tl.num_programs(0) * TILE):
        i = start + tl.arange(0, TILE)
        x = tl.load(PACK + i).to(tl.uint32)
        negative = ((x >> 3) & 0x11111111) * 7
        digits = ((x & 0x77777777) ^ negative) + (0x77777777 - negative)
        tl.store(PACK + i, digits.to(tl.int32))


def recode_digits_(packed):
    """Convert the rank-local device copy once, leaving the checkpoint untouched."""
    assert packed.dtype == torch.uint8 and packed.is_contiguous() and packed.numel() % 8192 == 0
    _recode_digits[(64,)](packed.view(torch.int32), packed.numel() // 4, 2048, compile_mode="simt_only")


@triton.jit
def _biased_pair(p, encoded, PREPARED: tl.constexpr):
    scale = (encoded << 21).to(tl.float32, bitcast=True)
    if PREPARED:
        # At exponent 23 each consecutive FP32 bit pattern increments by 1.
        even = ((p & 15) | 0x4B000000).to(tl.float32, bitcast=True) - 8388615.0
        odd = (((p >> 4) & 15) | 0x4B000000).to(tl.float32, bitcast=True) - 8388615.0
    else:
        even = ((p & 15).to(tl.int32) - 7).to(tl.float32)
        odd = (((p >> 4) & 15).to(tl.int32) - 7).to(tl.float32)
    # The mantissa product is at most 7*7, hence exactly representable
    # in BF16. The low halfwords of the FP32 results are always zero.
    a = (even * scale).to(tl.uint32, bitcast=True)
    b = (odd * scale).to(tl.uint32, bitcast=True)
    return (a >> 16) | (b & 0xFFFF0000)


@triton.jit
def _unpack_u32(
    PACK, META, IDS, COUNTS, OUT, GROUPS: tl.constexpr, SIZE: tl.constexpr, TILE: tl.constexpr, PREPARED: tl.constexpr
):
    tiles: tl.constexpr = SIZE // TILE
    for tile in range(tl.program_id(0), GROUPS * tiles, tl.num_programs(0)):
        group = tile // tiles
        if tl.load(COUNTS + group) > 0:
            expert = tl.load(IDS + group).to(tl.int32)
            base = expert * SIZE + tile % tiles * TILE
            dst = group * SIZE + tile % tiles * TILE
            i = tl.arange(0, TILE // 4)
            x = tl.load(PACK + base // 4 + i).to(tl.uint32)
            m = tl.load(META + base // 32 + i // 8).to(tl.uint32)
            j = i * 4 % 32
            d8 = (m >> (8 + j // 4)) & 1
            d4 = m >> (16 + j // 2)
            common = (m & 255) + 308 + (d8 << 2)
            # Convert eight sign-magnitude digits to excess-7 at once.
            # 0..14 fits in one nibble with no carries; both zeros map to 7.
            if not PREPARED:
                negative = ((x >> 3) & 0x11111111) * 7
                x = ((x & 0x77777777) ^ negative) + (0x77777777 - negative)
            s0 = common + ((d4 & 1) << 2)
            s1 = common + ((d4 & 2) << 1)
            p0 = _biased_pair(x, s0, PREPARED)
            p1 = _biased_pair(x >> 8, s0, PREPARED)
            p2 = _biased_pair(x >> 16, s1, PREPARED)
            p3 = _biased_pair(x >> 24, s1, PREPARED)
            a = p0.to(tl.uint64) | (p1.to(tl.uint64) << 32)
            b = p2.to(tl.uint64) | (p3.to(tl.uint64) << 32)
            tl.store(OUT + dst // 2 + i * 2, a.to(tl.int64))
            tl.store(OUT + dst // 2 + i * 2 + 1, b.to(tl.int64))


def unpack_u32(payload, scales, ids, counts, result, *, prepared=False):
    """Load four HiF4 bytes together and issue two 64-bit BF16 stores."""
    size = payload.size(1) * payload.size(2)
    assert size % 4096 == 0 and payload.dtype == scales.dtype == torch.uint8
    assert result.dtype == torch.bfloat16 and result.numel() == ids.numel() * size * 2
    _unpack_u32[(64,)](
        payload.view(torch.int32),
        scales.view(torch.int32),
        ids,
        counts,
        result.view(torch.int64),
        ids.numel(),
        size,
        4096,
        prepared,
        enable_fp_fusion=False,
        compile_mode="simt_only",
    )
    return result


def build_pair_table(device):
    """Index [E6M2 + 4 * (scale8 + scale4), packed_byte] -> two BF16 values."""
    # Multiplying E6M2 by two is adding four to the integer encoding.
    # Include the extra two exponents, keeping the full table at 264 KiB.
    byte = torch.arange(256, dtype=torch.int32, device="cpu")
    nibbles = torch.stack((byte & 15, byte >> 4), dim=1)
    magnitude = nibbles & 7
    signed = torch.where(nibbles < 8, magnitude, -magnitude)
    code = torch.arange(264, dtype=torch.int32, device="cpu")
    base = ((code + 316) << 21).view(torch.float32) * 0.25
    values = base[:, None, None] * signed[None, :, :]
    return values.bfloat16().contiguous().view(torch.int32).reshape(264, 256).to(device)


@triton.jit
def _lookup(
    PACKED,
    META,
    TABLE,
    IDS,
    COUNTS,
    OUT,
    GROUPS: tl.constexpr,
    BYTES: tl.constexpr,
    TILE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    tiles: tl.constexpr = BYTES // TILE
    for tile in range(tl.program_id(0), GROUPS * tiles, tl.num_programs(0)):
        group = tile // tiles
        if tl.load(COUNTS + group) > 0:
            expert = tl.load(IDS + group).to(tl.int32)
            lane = (tile % tiles) * (TILE // WIDTH) + tl.arange(0, TILE // WIDTH)
            src = expert * (BYTES // WIDTH) + lane
            packed = tl.load(PACKED + src).to(tl.uint32)
            meta = tl.load(META + src // (32 // WIDTH)).to(tl.uint32)
            # Four input bytes use one shared Lv2 flag and two Lv3 flags.
            d8 = (meta >> (8 + (lane * WIDTH % 32) // 4)) & 1
            d4 = meta >> (16 + (lane * WIDTH % 32) // 2)
            base = ((meta & 255) << 8) + (d8 << 10)
            first = (base + ((d4 & 1) << 10)).to(tl.int32)
            dst = group * BYTES + lane * WIDTH
            p0 = tl.load(TABLE + first + (packed & 255).to(tl.int32))
            tl.store(OUT + dst, p0)
            if WIDTH >= 2:
                p1 = tl.load(TABLE + first + ((packed >> 8) & 255).to(tl.int32))
                tl.store(OUT + dst + 1, p1)
            if WIDTH == 4:
                second = (base + ((d4 & 2) << 9)).to(tl.int32)
                p2 = tl.load(TABLE + second + ((packed >> 16) & 255).to(tl.int32))
                p3 = tl.load(TABLE + second + (packed >> 24).to(tl.int32))
                tl.store(OUT + dst + 2, p2)
                tl.store(OUT + dst + 3, p3)


def unpack_lookup(payload, scales, ids, counts, result, table, *, width=1, tile=2048, cores=64):
    nbytes = payload.size(1) * payload.size(2)
    if width not in (1, 2, 4) or nbytes % tile or tile % 32:
        raise ValueError(f"Invalid packed HiF4 load width={width}, tile={tile}")
    assert result.dtype == torch.bfloat16 and result.is_contiguous() and result.size(0) == ids.numel()
    assert result.numel() == ids.numel() * nbytes * 2
    dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[width]
    _lookup[(cores,)](
        payload.view(dtype),
        scales.view(torch.int32),
        table,
        ids,
        counts,
        result.view(torch.int32),
        ids.numel(),
        nbytes,
        tile,
        width,
        compile_mode="simt_only",
    )
    return result


@triton.jit(do_not_specialize=["groups"])
def _prefill_qdq(X, OUTPUT, SCALES, VALUES, groups, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    cols = tl.arange(0, WIDTH)
    for start in range(tl.program_id(0) * ROWS, groups, tl.num_programs(0) * ROWS):
        rows = start + tl.arange(0, ROWS)
        offset = rows[:, None] * WIDTH + cols[None, :]
        mask = rows[:, None] < groups
        value = tl.load(X + offset, mask, other=0)
        if SCALES is None:
            result = _qdq64(value.to(tl.float32), ROWS, WIDTH)
        else:
            result = _mxfp8_qdq32(value, SCALES, VALUES)
        tl.store(OUTPUT + offset, result, mask)


def prefill_qdq(x, tables=None):
    """Same arithmetic as the graph kernel, with a dynamic row count."""
    width = 32 if tables is not None else 64
    assert x.dtype == torch.bfloat16 and x.shape[-1] % width == 0
    if x.numel() == 0:
        return x
    x = x.contiguous()
    out = torch.empty_like(x)
    groups = x.numel() // width
    rows = 128
    _prefill_qdq[(min(triton.cdiv(groups, rows), 64),)](
        x,
        out,
        *(tables or (None, None)),
        groups,
        rows,
        width,
        enable_fp_fusion=False,
    )
    return out
