# SPDX-License-Identifier: Apache-2.0
"""Probe the A5 DSL MLA with packed 512-wide NoPE rows and GLM TP4 heads."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
import torch_npu
from ops.mixed_quant_sparse_flash_mla import mixed_quant_sparse_flash_mla
from ops.mixed_quant_sparse_flash_mla_metadata import mixed_quant_sparse_flash_mla_metadata

from vllm_ascend.model_loader.glm_hif4.dsa_fp4 import FP4_GROUP_SIZE, pack_nope_rows

PAGE = 128
DIM = 512
TP4_HEADS = 16
KERNEL_HEADS = 64
TOPK = 2048


def packed_pages(generator, pages):
    shape = (pages, PAGE, 1, DIM // FP4_GROUP_SIZE, FP4_GROUP_SIZE)
    values = torch.randn(shape, generator=generator) * (torch.rand(shape[:-1], generator=generator)[..., None] + 0.05)
    # Include every E2M1 halfway point, an all-zero group and a different adjacent scale.
    values[0, 0, 0, 0] = torch.tensor(
        [0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5]
    )
    values[0, 0, 0, 1].zero_()
    values[0, 0, 0, 2].fill_(2.25)
    values = values.bfloat16()
    maximum = values.float().abs().amax(-1, keepdim=True)
    scale = torch.where(maximum == 0, 1, maximum / 6).bfloat16()
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    normalized = values.float().abs() / scale.float()
    # Put even codes first so argmin implements even ties independently of the writer.
    order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])
    code = order[(normalized.unsqueeze(-1) - levels[order]).abs().argmin(dim=-1)]
    signed_code = code | ((values < 0).long() << 3)
    code_bytes = signed_code.flatten(-2).to(torch.uint8)
    nibbles = code_bytes[..., ::2] | (code_bytes[..., 1::2] << 4)
    expected = torch.cat((nibbles, scale.squeeze(-1).contiguous().view(torch.uint8)), -1)
    packed = pack_nope_rows(values.flatten(-2).npu())
    torch.testing.assert_close(packed.cpu(), expected, atol=0, rtol=0)
    reference = (levels[code].copysign(values) * scale.float()).flatten(-2).squeeze(2)
    assert packed.shape == (pages, PAGE, 1, 320)
    return packed, reference


def probe(name, sequence_rows, key_counts, *, ori_rows, graph, repeats=20):
    generator = torch.Generator().manual_seed(81)
    queries = torch.randn(len(key_counts), TP4_HEADS, DIM, generator=generator).bfloat16()
    scale = 256**-0.5
    blocks = (max(key_counts) + PAGE - 1) // PAGE
    batches = len(sequence_rows) - 1
    physical = torch.arange(batches * blocks).reshape(batches, blocks).flip(dims=(1,)).int()
    packed, reference = packed_pages(generator, batches * blocks)
    keys = torch.zeros((len(key_counts), 1, TOPK), dtype=torch.int32)
    counts = torch.tensor(key_counts, dtype=torch.int32).unsqueeze(1)
    expected = []
    for req, (start, end) in enumerate(zip(sequence_rows, sequence_rows[1:])):
        for row in range(start, end):
            n = key_counts[row]
            indices = torch.randperm(n, generator=generator).int()
            keys[row, 0, :n] = indices
            selected = reference[physical[req, indices // PAGE], indices % PAGE]
            if ori_rows:
                selected = torch.cat((torch.zeros(ori_rows, DIM), selected), dim=0)
            q = queries[row].float()
            scores = q @ selected.T * scale
            expected.append((scores.softmax(dim=-1) @ selected).bfloat16())
    expected = torch.stack(expected)

    queries = F.pad(queries, (0, 0, 0, KERNEL_HEADS - TP4_HEADS)).contiguous().npu()
    starts = torch.tensor(sequence_rows, dtype=torch.int32, device="npu")
    original = torch.zeros((1, PAGE, 1, 544), dtype=torch.uint8, device="npu")
    original_indices = torch.zeros((len(key_counts), 1, max(ori_rows, 1)), dtype=torch.int32, device="npu")
    orig_counts = torch.full_like(counts, ori_rows, device="npu")
    original_table = torch.zeros((batches, 1), dtype=torch.int32, device="npu")
    keys, physical, counts = (tensor.npu() for tensor in (keys, physical, counts))
    sinks = torch.full((KERNEL_HEADS,), -80.0, dtype=torch.float32, device="npu")
    output = torch.empty_like(queries)
    lse = torch.empty(0, dtype=torch.float32, device="npu")

    def attention():
        metadata = mixed_quant_sparse_flash_mla_metadata(
            orig_counts,
            counts,
            cu_seqlens_q=starts,
            num_heads_q=KERNEL_HEADS,
            num_heads_kv=1,
            head_dim=DIM,
            quant_mode=1,
            has_cmp_kv=True,
        )
        mixed_quant_sparse_flash_mla(
            queries,
            ori_kv=original,
            cmp_kv=packed,
            ori_sparse_indices=original_indices,
            cmp_sparse_indices=keys,
            ori_block_table=original_table,
            cmp_block_table=physical,
            cu_seqlens_q=starts,
            ori_topk_length=orig_counts,
            cmp_topk_length=counts,
            sinks=sinks,
            metadata=metadata,
            quant_mode=1,
            softmax_scale=scale,
            out=output,
            lse=lse,
        )

    def read():
        torch.npu.synchronize()
        return output[:, :TP4_HEADS].cpu()

    print(f"Launching {name}", flush=True)
    attention()
    actual = read()
    torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.015)
    report = {
        "case": name,
        "query_rows": len(key_counts),
        "active_fp8_keys_per_query": ori_rows,
        "min_fp4_keys": min(key_counts),
        "max_fp4_keys": max(key_counts),
        "native_vs_reference_max_abs": float((actual.float() - expected.float()).abs().max()),
        "native_vs_reference_nmse": float(
            (actual.float() - expected.float()).square().sum() / expected.float().square().sum()
        ),
    }
    print(json.dumps(report), flush=True)
    if graph:
        print(f"Capturing {name}", flush=True)
        captured = torch.npu.NPUGraph()
        with torch.npu.graph(captured):
            attention()
        output.fill_(float("nan"))
        captured.replay()
        torch.testing.assert_close(read(), actual, rtol=0, atol=0)
        start = perf_counter()
        for _ in range(repeats):
            captured.replay()
        torch.npu.synchronize()
        report["aclgraph_ms"] = (perf_counter() - start) * 1000 / repeats
        report["aclgraph_matches_eager"] = True
        print(json.dumps(report), flush=True)
    return report


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--graph", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch_npu.npu.set_device(0)
    results = [
        probe("mixed_control", (0, 1), (11,), ori_rows=1, graph=False),
        probe("fp4_only_decode", (0, 1, 2), (2048, 257), ori_rows=0, graph=args.graph),
        probe("fp4_only_prefill", (0, 3, 5), (1, 2, 3, 129, 130), ori_rows=0, graph=args.graph),
    ]
    result = {
        "scope": "a5_cannbot_dsl_mqsmla_synthetic_nope",
        "logical_heads": TP4_HEADS,
        "padded_heads": KERNEL_HEADS,
        "cases": results,
    }
    staging = args.output.with_suffix(".partial")
    staging.write_text(json.dumps(result, indent=2) + "\n")
    staging.replace(args.output)


if __name__ == "__main__":
    main()
