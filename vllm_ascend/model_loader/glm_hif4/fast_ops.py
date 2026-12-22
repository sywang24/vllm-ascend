# SPDX-License-Identifier: Apache-2.0
"""HiF4 and MXFP8 activation QDQ for fixed-shape decode graphs."""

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
