# SPDX-License-Identifier: Apache-2.0
"""HiF4 and MXFP8 activation QDQ for variable-length prefill batches."""

import torch
from vllm.triton_utils import tl, triton

from .fast_ops import _mxfp8_qdq32, _qdq64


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
