# SPDX-License-Identifier: Apache-2.0
"""Ascend kernels for the HiF4 numerical simulation."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _qdq64(value, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # Match the pinned ModelSlim codec, including the BF16 reciprocal and
    # the E6M2 tie-to-even rounding of the shared scale.
    blocks: tl.constexpr = ROWS * WIDTH // 64
    abs4 = tl.reshape(tl.abs(value), (blocks * 16, 4))
    max4 = tl.max(abs4, 1)
    max8 = tl.max(tl.reshape(max4, (blocks * 8, 2)), 1)
    peak = tl.max(tl.reshape(max8, (blocks, 8)), 1)
    target = (peak * 0.142578125).to(tl.bfloat16).to(tl.float32)
    target = tl.minimum(tl.maximum(target, 3.552713678800501e-15), 49152.0)
    bits = target.to(tl.int32, bitcast=True)
    e6m2 = (bits + 0xFFFFF + ((bits >> 21) & 1)) & -0x200000
    base = e6m2.to(tl.float32, bitcast=True)
    reciprocal = (1.0 / base).to(tl.bfloat16).to(tl.float32)
    coarse = 1.0 + (tl.reshape(max8, (blocks, 8)) * reciprocal[:, None] >= 4.0).to(tl.float32)
    fine = 1.0 + (tl.reshape(max4, (blocks, 8, 2)) * reciprocal[:, None, None] >= 2.0 * coarse[:, :, None]).to(
        tl.float32
    )
    factor = tl.reshape(fine * coarse[:, :, None], (blocks * 16, 1))
    recip4 = tl.reshape(tl.broadcast_to(reciprocal[:, None], (blocks, 16)), (blocks * 16, 1))
    base4 = tl.reshape(tl.broadcast_to(base[:, None], (blocks, 16)), (blocks * 16, 1))
    magnitude = tl.minimum(tl.floor(abs4 * recip4 * (4.0 / factor) + 0.5), 7.0)
    sign = tl.where(tl.reshape(value, (blocks * 16, 4)) < 0, -1.0, 1.0)
    return tl.reshape(magnitude * 0.25 * sign * factor * base4, (ROWS, WIDTH))


@triton.jit
def _mxfp8_qdq32(value, SCALES, VALUES):
    bits = value.to(tl.uint16, bitcast=True).to(tl.int32)
    absolute = bits & 0x7FFF
    peak = tl.max(absolute, 1)
    shared = tl.load(SCALES + peak).to(tl.int32)
    rounded = tl.load(VALUES + shared[:, None] * 32768 + absolute).to(tl.uint16).to(tl.int32)
    output = rounded | (bits & 0x8000)
    return output.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _activation_qdq(X, OUTPUT, SCALES, VALUES, GROUPS: tl.constexpr, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    columns = tl.arange(0, WIDTH)
    for start in range(tl.program_id(0) * ROWS, GROUPS, tl.num_programs(0) * ROWS):
        rows = start + tl.arange(0, ROWS)
        offset = rows[:, None] * WIDTH + columns[None, :]
        mask = rows[:, None] < GROUPS
        value = tl.load(X + offset, mask, other=0)
        if SCALES is None:
            result = _qdq64(value.to(tl.float32), ROWS, WIDTH)
        else:
            result = _mxfp8_qdq32(value, SCALES, VALUES)
        tl.store(OUTPUT + offset, result, mask)


def activation_qdq(values, *, mxfp8_tables=None):
    width = 64 if mxfp8_tables is None else 32
    assert values.dtype == torch.bfloat16 and values.shape[-1] % width == 0
    values = values.contiguous()
    groups = values.numel() // width
    if not groups:
        return values
    rows = 16 if groups <= 1024 else 128
    output = torch.empty_like(values)
    _activation_qdq[(min(triton.cdiv(groups, rows), 64),)](
        values,
        output,
        *(mxfp8_tables or (None, None)),
        groups,
        rows,
        width,
        enable_fp_fusion=False,
    )
    return output


@torch.no_grad()
def build_mxfp8_activation_tables(device):
    from msmodelslim.core.dtype_ops.mxfp8_ops import Mxfp8

    magnitudes = torch.arange(32768, dtype=torch.int32, device=device).to(torch.int16).view(torch.bfloat16)
    shared = Mxfp8.calc_qparam_sym(magnitudes.float().view(-1, 1)).reshape(-1)
    codes = torch.arange(256, device=device, dtype=torch.int32).to(torch.uint8).reshape(-1, 1, 1)
    # Use the installed reference to reproduce its rounding and underflow,
    # including at BF16 ties where equivalent algebra can change the result.
    table = torch.empty((256, 32768), dtype=torch.int16, device=device)
    for start in range(0, 256, 32):
        group = codes[start : start + 32]
        values = magnitudes.float().expand(group.size(0), -1).contiguous()
        quantized, scale = Mxfp8.quantize_sym(values, group, ste_clamp=False)
        restored = Mxfp8.dequantize_sym(quantized, scale).bfloat16()
        table[start : start + group.size(0)].copy_(restored.view(torch.int16))
    return shared.contiguous(), table


@triton.jit(do_not_specialize=["EXPERTS"])
def _unpack(
    PACKED,
    SCALES,
    IDS,
    COUNTS,
    OUTPUT,
    EXPERTS,
    OUT: tl.constexpr,
    IN: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    tiles_in: tl.constexpr = IN // COLS
    tiles_out: tl.constexpr = OUT // ROWS
    tiles_per_expert: tl.constexpr = tiles_in * tiles_out
    for tile in range(tl.program_id(0), EXPERTS * tiles_per_expert, tl.num_programs(0)):
        index = tile // tiles_per_expert
        if COUNTS is not None:
            active = tl.load(COUNTS + index) > 0
        else:
            active = True
        if active:
            _unpack_tile(PACKED, SCALES, IDS, OUTPUT, tile, index, OUT, IN, ROWS, COLS)


@triton.jit
def _unpack_tile(
    PACKED,
    SCALES,
    IDS,
    OUTPUT,
    tile,
    index,
    OUT: tl.constexpr,
    IN: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    tiles_in: tl.constexpr = IN // COLS
    tiles_per_expert: tl.constexpr = tiles_in * (OUT // ROWS)
    local = tile % tiles_per_expert
    expert = tl.load(IDS + index).to(tl.int32)
    cols = (local % tiles_in) * COLS + tl.arange(0, COLS)
    rows = (local // tiles_in) * ROWS + tl.arange(0, ROWS)
    weights = (expert * OUT + rows[None, :]) * (IN // 2) + cols[:, None] // 2
    packed = tl.load(PACKED + weights).to(tl.int32)
    code = (packed >> ((cols[:, None] & 1) * 4)) & 15
    block = (expert * OUT + rows[None, :]) * (IN // 16) + (cols[:, None] // 64) * 4
    s1 = tl.load(SCALES + block).to(tl.int32)
    s2 = tl.load(SCALES + block + 1).to(tl.int32)
    s3 = tl.load(SCALES + block + 2 + (cols[:, None] % 64) // 32).to(tl.int32)
    base = ((s1 + 316) << 21).to(tl.float32, bitcast=True)
    factor8 = 1.0 + ((s2 >> ((cols[:, None] % 64) // 8)) & 1).to(tl.float32)
    factor4 = 1.0 + ((s3 >> ((cols[:, None] % 32) // 4)) & 1).to(tl.float32)
    mantissa = ((code & 7).to(tl.float32) * 0.25) * (1 - 2 * (code >> 3))
    value = mantissa * factor8 * factor4 * base
    out = (index * IN + cols[:, None]) * OUT + rows[None, :]
    tl.store(OUTPUT + out, value)


def unpack_experts(payload, scales, ids, dtype, *, counts=None, result=None):
    _, outputs, half_inputs = payload.shape
    inputs = half_inputs * 2
    assert payload.is_contiguous() and scales.is_contiguous()
    assert outputs % 32 == 0 and inputs % 64 == 0
    if result is None:
        result = torch.empty((ids.numel(), inputs, outputs), device=payload.device, dtype=dtype)
    _unpack[(64,)](
        payload,
        scales,
        ids,
        counts,
        result,
        ids.numel(),
        outputs,
        inputs,
        32,
        64,
        enable_fp_fusion=False,
    )
    return result


@triton.jit
def _unpack_coalesced(
    PACKED,
    SCALES,
    IDS,
    COUNTS,
    OUTPUT,
    EXPERTS: tl.constexpr,
    OUT: tl.constexpr,
    IN: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    OUTPUT_NK: tl.constexpr,
    NARROW: tl.constexpr,
):
    input_tiles: tl.constexpr = IN // COLS
    expert_tiles: tl.constexpr = input_tiles * (OUT // ROWS)
    for tile in range(tl.program_id(0), EXPERTS * expert_tiles, tl.num_programs(0)):
        index = tile // expert_tiles
        if tl.load(COUNTS + index) > 0:
            expert = tl.load(IDS + index).to(tl.int32)
            local = tile % expert_tiles
            col_start = local % input_tiles * COLS
            rows = local // input_tiles * ROWS + tl.arange(0, ROWS)
            cols = col_start + tl.arange(0, COLS)
            byte_cols = col_start // 2 + tl.arange(0, COLS // 2)
            row = expert * OUT + rows
            packed = tl.load(PACKED + row[:, None] * (IN // 2) + byte_cols[None, :])
            if not NARROW:
                packed = packed.to(tl.int32)
            codes = tl.reshape(tl.interleave(packed & 15, packed >> 4), (ROWS, COLS))
            groups = col_start // 64 + tl.arange(0, COLS // 64)
            group = row[:, None] * (IN // 16) + groups[None, :] * 4
            scale = tl.load(SCALES + group).to(tl.int32)
            scale_dtype: tl.constexpr = tl.uint16 if NARROW else tl.int32
            s8 = tl.load(SCALES + group + 1).to(scale_dtype)
            s4_low = tl.load(SCALES + group + 2).to(scale_dtype)
            s4_high = tl.load(SCALES + group + 3).to(scale_dtype)
            s4 = s4_low | (s4_high << 8)
            base = ((scale + 316) << 21).to(tl.float32, bitcast=True) * 0.25
            in_group = tl.arange(0, 64).to(scale_dtype)
            bit8 = (s8[:, :, None] >> (in_group[None, None, :] // 8)) & 1
            bit4 = (s4[:, :, None] >> (in_group[None, None, :] // 4)) & 1
            if NARROW:
                code = tl.reshape(codes, (ROWS, COLS // 64, 64)).to(tl.uint16)
                magnitude = ((code & 7) << (bit8 + bit4)).to(tl.int16)
                signed = tl.where(code < 8, magnitude, -magnitude)
            else:
                signed = tl.reshape((codes & 7) * (1 - 2 * (codes >> 3)), (ROWS, COLS // 64, 64))
                signed = signed * (1 + bit8) * (1 + bit4)
            values = tl.reshape(signed.to(tl.float32) * base[:, :, None], (ROWS, COLS))
            if OUTPUT_NK:
                dst = (index * OUT + rows[:, None]) * IN + cols[None, :]
                tl.store(OUTPUT + dst, values)
            else:
                dst = (index * IN + cols[:, None]) * OUT + rows[None, :]
                tl.store(OUTPUT + dst, tl.trans(values))


def unpack_experts_coalesced(
    payload, scales, ids, counts, result, rows=32, columns=256, *, output_nk=False, cores=64, narrow=False
):
    capacity = result.size(0)
    _, outputs, half_inputs = payload.shape
    inputs = half_inputs * 2
    _unpack_coalesced[(cores,)](
        payload,
        scales,
        ids,
        counts,
        result,
        capacity,
        outputs,
        inputs,
        rows,
        columns,
        output_nk,
        narrow,
        enable_fp_fusion=False,
    )
    return result


@triton.jit
def _unpack_byte_pair(PACKED, META, IDS, COUNTS, OUT, GROUPS: tl.constexpr, BYTES: tl.constexpr, TILE: tl.constexpr):
    tiles: tl.constexpr = BYTES // TILE
    for tile in range(tl.program_id(0), GROUPS * tiles, tl.num_programs(0)):
        group = tile // tiles
        if tl.load(COUNTS + group) > 0:
            expert = tl.load(IDS + group).to(tl.int32)
            offset = (tile % tiles) * TILE + tl.arange(0, TILE)
            coords = expert * BYTES + offset
            packed = tl.load(PACKED + coords).to(tl.int32)
            # Each metadata word governs 32 bytes. Both nibbles in a byte
            # share the same group-of-eight and group-of-four scale bits.
            meta = tl.load(META + coords // 32).to(tl.uint32)
            scale2 = (meta >> (8 + (offset % 32) // 4)) & 1
            scale4 = (meta >> (16 + (offset % 32) // 2)) & 1
            exponent_bits = ((meta & 255) + 308 + (scale2 + scale4) * 4) << 21
            scale = exponent_bits.to(tl.float32, bitcast=True)
            even_mag = ((packed & 7).to(tl.float32) * scale).to(tl.bfloat16)
            odd_mag = (((packed >> 4) & 7).to(tl.float32) * scale).to(tl.bfloat16)
            even_sign = tl.where((packed & 7) != 0, packed & 8, 0).to(tl.uint32) << 12
            odd_sign = tl.where((packed & 112) != 0, packed & 128, 0).to(tl.uint32) << 8
            even = even_mag.to(tl.uint16, bitcast=True).to(tl.uint32) | even_sign
            odd = odd_mag.to(tl.uint16, bitcast=True).to(tl.uint32) | odd_sign
            tl.store(OUT + group * BYTES + offset, (even | (odd << 16)).to(tl.int32))


def unpack_experts_byte_pairs(payload, scales, ids, counts, result, *, tile, mode):
    groups = result.size(0)
    size = payload.size(1) * payload.size(2)
    assert size % tile == 0
    _unpack_byte_pair[(64,)](
        payload,
        scales.view(torch.int32),
        ids,
        counts,
        result.view(torch.int32),
        groups,
        size,
        tile,
        enable_fp_fusion=False,
        compile_mode=mode,
    )
    return result


@triton.jit
def _packed_expert_matmul(
    X,
    PACKED,
    SCALES,
    IDS,
    ENDS,
    RESULT,
    GROUPS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    n_tiles: tl.constexpr = N // BN
    m_lane = tl.arange(0, BM)
    k_lane = tl.arange(0, BK)
    byte_lane = tl.arange(0, BK // 2)
    scale_lane = tl.arange(0, BK // 64)
    group_lane = tl.arange(0, 64)
    for tile in range(tl.program_id(0), GROUPS * n_tiles, tl.num_programs(0)):
        group = tile // n_tiles
        end = tl.load(ENDS + group).to(tl.int32)
        start = tl.load(ENDS + group - 1, group > 0, other=0).to(tl.int32)
        if end > start:
            expert = tl.load(IDS + group).to(tl.int32)
            n = (tile % n_tiles) * BN + tl.arange(0, BN)
            weight_row = expert * N + n
            for m0 in range(start, end, BM):
                m = m0 + m_lane
                acc = tl.zeros((BM, BN), tl.float32)
                for k0 in range(0, K, BK):
                    a = tl.load(X + m[:, None] * K + k0 + k_lane[None, :], m[:, None] < end, other=0)
                    byte = tl.load(PACKED + weight_row[:, None] * (K // 2) + k0 // 2 + byte_lane[None, :]).to(tl.int32)
                    codes = tl.reshape(tl.interleave(byte & 15, byte >> 4), (BN, BK // 64, 64))
                    meta = weight_row[:, None] * (K // 16) + (k0 // 64 + scale_lane[None, :]) * 4
                    base = ((tl.load(SCALES + meta).to(tl.int32) + 316) << 21).to(tl.float32, bitcast=True)
                    scale8 = tl.load(SCALES + meta + 1).to(tl.int32)
                    scale4 = tl.load(SCALES + meta + 2).to(tl.int32)
                    scale4 |= tl.load(SCALES + meta + 3).to(tl.int32) << 8
                    factor8 = 1 + ((scale8[:, :, None] >> (group_lane[None, None, :] // 8)) & 1)
                    factor4 = 1 + ((scale4[:, :, None] >> (group_lane[None, None, :] // 4)) & 1)
                    signed = (codes & 7) * (1 - 2 * (codes >> 3))
                    weight = (signed * factor8 * factor4).to(tl.float32) * (base[:, :, None] * 0.25)
                    b = tl.reshape(weight, (BN, BK)).to(tl.bfloat16)
                    acc = tl.dot(a, tl.trans(b), acc)
                tl.store(RESULT + m[:, None] * N + n[None, :], acc, m[:, None] < end)


def packed_expert_matmul(x, payload, scales, ids, counts, *, block_n=64, block_k=256, cores=32):
    """Multiply grouped BF16 rows by packed HiF4 weights without a full BF16 weight tensor."""
    _, outputs, half_inputs = payload.shape
    inputs = half_inputs * 2
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == inputs
    assert outputs % block_n == 0 and inputs % block_k == 0 and block_k % 64 == 0
    ends = counts.cumsum(0, dtype=torch.int32)
    result = x.new_empty((x.shape[0], outputs))
    _packed_expert_matmul[(cores,)](
        x,
        payload,
        scales,
        ids,
        ends,
        result,
        ids.numel(),
        outputs,
        inputs,
        16,
        block_n,
        block_k,
        enable_fp_fusion=False,
    )
    return result
