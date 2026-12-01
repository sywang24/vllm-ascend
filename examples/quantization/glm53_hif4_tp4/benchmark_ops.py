# SPDX-License-Identifier: Apache-2.0
# Benchmark callbacks are called synchronously by measure before the loop advances.
# ruff: noqa: B023
"""Measure isolated TP4-sized operators and compare them with the eager path."""

import json
import sys
import traceback
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
import torch_npu
from msmodelslim.core.dtype_ops.hifp4_ops import hif4_pack
from safetensors import safe_open

from vllm_ascend.model_loader.glm_hif4.fast_ops import unpack_experts, unpack_experts_coalesced
from vllm_ascend.model_loader.glm_hif4.runtime import (
    _grouped_matmul,
    _keypool_decode,
    _keypool_reference,
    hif4_qdq,
    mxfp8_qdq,
    unpack_hif4,
)


def _measure(name, original, candidate, *args, compare=None, repeats=3):
    torch.npu.synchronize()
    expected = original(*args)
    torch.npu.synchronize()
    actual = candidate(*args)
    torch.npu.synchronize()
    if compare is None:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        compare(expected, actual)

    def average_ms(operation):
        start = perf_counter()
        for _ in range(repeats):
            operation(*args)
        torch.npu.synchronize()
        return (perf_counter() - start) * 1000 / repeats

    old = average_ms(original)
    new = average_ms(candidate)
    print(json.dumps({"test": name, "reference_ms": old, "optimized_ms": new, "speedup": old / new}), flush=True)


def measure(name, original, candidate, *args, **kwargs):
    try:
        _measure(name, original, candidate, *args, **kwargs)
    except Exception as error:
        traceback.print_exc()
        print(json.dumps({"test": name, "error": str(error)}), flush=True)


def probe_hif4_antiquant():
    """Check exact HiF4 reconstruction with CANN's grouped INT8 antiquantization."""
    for outputs, inputs in ((1024, 4096), (4096, 512)):
        device = "npu:0"
        weights = torch.randn(8, outputs, inputs, device=device, dtype=torch.bfloat16)
        payload, metadata = hif4_pack(weights)
        exact = unpack_hif4(payload, metadata).transpose(1, 2).contiguous()
        bits = ((metadata[..., 0].to(torch.int32) + 316) << 21).contiguous()
        scales = (bits.view(torch.float32) * 0.25).transpose(1, 2).contiguous().bfloat16()
        codes = (exact.float() / scales.float().repeat_interleave(64, dim=1)).to(torch.int8)
        del weights
        torch.testing.assert_close(
            (codes.float() * scales.float().repeat_interleave(64, dim=1)).bfloat16(),
            exact,
            atol=0,
            rtol=0,
        )
        groups = torch.tensor([0, 3, 0, 2, 1, 4, 0, 2], dtype=torch.int64, device=device)
        x = hif4_qdq(torch.randn(12, inputs, device=device, dtype=torch.bfloat16))

        def reference():
            return torch_npu.npu_grouped_matmul(
                x=[x],
                weight=[exact],
                group_list=groups,
                group_list_type=1,
                group_type=0,
                split_item=2,
            )[0]

        def compare(expected, actual):
            d = (expected.float() - actual.float()).abs()
            print(
                json.dumps(
                    {
                        "outputs": outputs,
                        "inputs": inputs,
                        "different": int(d.count_nonzero()),
                        "max_abs": float(d.max()),
                    }
                ),
                flush=True,
            )
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)

        for layout in ("nd", "nz"):
            weight = codes if layout == "nd" else torch_npu.npu_format_cast(codes, 29)
            for width in (32, 64):
                scale = scales.repeat_interleave(2, dim=1) if width == 32 else scales

                def candidate():
                    return torch_npu.npu_grouped_matmul(
                        x=[x],
                        weight=[weight],
                        antiquant_scale=[scale],
                        group_list=groups,
                        group_list_type=1,
                        group_type=0,
                        split_item=2,
                        output_dtype=x.dtype,
                    )[0]

                measure(f"hif4_int8_gmm_{outputs}_{layout}_{width}", reference, candidate, compare=compare)


def probe_packed_expert_matmul(root, *, layouts=False, narrow=False, byte_pairs=False):
    from vllm_ascend.model_loader.glm_hif4.fast_ops import packed_expert_matmul, unpack_experts_byte_pairs

    root = Path(root)
    experiments = ((8, 8), (32, 64), (128, 256), (288, 1024))
    for name in ("gate_up", "down"):
        with (
            safe_open(root / "experts/layer03.safetensors", framework="pt") as weight,
            safe_open(root / "calibration/heldout-rank0-layer03.safetensors", framework="pt") as capture,
        ):
            if weight.metadata()["method"] != "higptq_algorithm1_group64_paper_implementation":
                raise ValueError("Expected a HiGPTQ expert shard")
            planes, scales, activations = [], [], []
            for expert in range(288):
                prefix = f"model.language_model.layers.3.mlp.experts.{expert}."
                activations.append(capture.get_tensor(f"{name}.{expert}"))
                if name == "gate_up":
                    keys = [prefix + projection + "_proj.weight" for projection in ("gate", "up")]
                    planes.append(torch.cat([weight.get_slice(k)[:512, :] for k in keys]))
                    scales.append(torch.cat([weight.get_slice(k + "_scale")[:512, :, :] for k in keys]))
                else:
                    key = prefix + "down_proj.weight"
                    planes.append(weight.get_slice(key)[:, :256].contiguous())
                    scales.append(weight.get_slice(key + "_scale")[:, :8, :].contiguous())
        payload, meta = torch.stack(planes).npu(), torch.stack(scales).npu()
        _, outputs, half_inputs = payload.shape
        for experts, rows in experiments:
            # Include zero groups and unequal group sizes with stable routed-row order.
            active = [idx for idx in range(experts) if idx % 7]
            sizes = [0] * experts
            for idx in range(rows):
                sizes[active[idx % len(active)]] += 1
            ids = torch.arange(experts, dtype=torch.int32, device="npu")
            counts = torch.tensor(sizes, dtype=torch.int64, device="npu")
            x = hif4_qdq(torch.cat([part[:count] for part, count in zip(activations, sizes)]).npu())
            assert x.dtype == torch.bfloat16 and x.shape == (rows, half_inputs * 2)
            scratch = x.new_empty((experts, half_inputs * 2, outputs))

            def reference():
                unpack_experts_coalesced(payload, meta, ids, counts, scratch, rows=32, columns=512)
                return torch_npu.npu_grouped_matmul(
                    x=[x],
                    weight=[scratch],
                    split_item=2,
                    group_list_type=1,
                    group_type=0,
                    group_list=counts,
                )[0]

            expected = reference()
            torch.npu.synchronize()
            if byte_pairs:
                nk = x.new_empty((experts, outputs, half_inputs * 2))
                for mode in ("simt_only", "simd"):
                    for tile in (512, 1024, 2048, 4096):

                        def candidate():
                            unpack_experts_byte_pairs(payload, meta, ids, counts, nk, tile=tile, mode=mode)
                            return torch_npu.npu_grouped_matmul(
                                x=[x],
                                weight=[nk.transpose(1, 2)],
                                split_item=2,
                                group_list_type=1,
                                group_type=0,
                                group_list=counts,
                            )[0]

                        measure(f"{name}-{experts}-{rows}-byte-pairs-{mode}-{tile}", reference, candidate, repeats=10)
                continue
            if layouts:
                nk = x.new_empty((experts, outputs, half_inputs * 2))
                configurations = (
                    (32, 512, 64, True),
                    (16, 512, 64, True),
                    (8, 1024, 64, True),
                    (32, 512, 128, False),
                    (64, 256, 64, False),
                    (16, 1024, 64, False),
                    (16, 512, 64, False),
                    (8, 512, 64, False),
                )
                if narrow:
                    configurations = (
                        (32, 512, 64, True),
                        (64, 512, 64, True),
                        (16, 512, 64, True),
                        (8, 1024, 64, True),
                        (16, 1024, 64, True),
                        (4, 2048, 64, True),
                        (8, 2048, 64, True),
                        (4, 4096, 64, True),
                    )
                for rows_tile, in_tile, cores, transposed in configurations:
                    if half_inputs * 2 < in_tile:
                        continue

                    def candidate():
                        unpack_experts_coalesced(
                            payload,
                            meta,
                            ids,
                            counts,
                            nk if transposed else scratch,
                            rows=rows_tile,
                            columns=in_tile,
                            cores=cores,
                            output_nk=transposed,
                            narrow=narrow,
                        )
                        matrix = nk.transpose(1, 2) if transposed else scratch
                        return torch_npu.npu_grouped_matmul(
                            x=[x],
                            weight=[matrix],
                            split_item=2,
                            group_list_type=1,
                            group_type=0,
                            group_list=counts,
                        )[0]

                    measure(
                        f"{name}-{experts}-{rows}-layout-{rows_tile}x{in_tile}-{cores}-{'nk' if transposed else 'kn'}",
                        reference,
                        candidate,
                        repeats=10,
                    )
                continue

            for block_n, block_k in ((64, 256), (128, 128), (128, 256)):
                print(
                    json.dumps(
                        {"projection": name, "groups": experts, "rows": rows, "block_n": block_n, "block_k": block_k}
                    ),
                    flush=True,
                )

                def candidate():
                    return packed_expert_matmul(x, payload, meta, ids, counts, block_n=block_n, block_k=block_k)

                def compare(baseline, actual):
                    delta = (baseline.float() - actual.float()).abs()
                    print(
                        json.dumps(
                            {
                                "different": int(delta.count_nonzero()),
                                "elements": delta.numel(),
                                "max_abs": float(delta.max()),
                                "reference_abs": float(expected.abs().max()),
                            }
                        ),
                        flush=True,
                    )
                    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)

                measure(
                    f"{name}-{experts}-{rows}-{block_n}x{block_k}", reference, candidate, compare=compare, repeats=10
                )


def probe_activation_qdq(root):
    from vllm_ascend.model_loader.glm_hif4.fast_ops import activation_qdq, build_mxfp8_activation_tables

    path = Path(root) / "calibration/heldout-rank0-layer03.safetensors"
    tables = build_mxfp8_activation_tables("npu")
    with safe_open(path, framework="pt") as capture:
        for count, width in ((1, 64), (1, 4096), (8, 4096), (192, 4096), (256, 512), (1024, 4096)):
            projection = "down" if width == 512 else "gate_up"
            sample = torch.cat([capture.get_tensor(f"{projection}.{n}") for n in range((count + 63) // 64)])
            x = sample[:count, :width].contiguous().npu()
            for hif4, reference in ((True, hif4_qdq), (False, mxfp8_qdq)):
                measure(
                    f"{'hif4' if hif4 else 'mxfp8'}-{count}x{width}",
                    reference,
                    lambda value: activation_qdq(value, mxfp8_tables=None if hif4 else tables),
                    x,
                    repeats=20,
                )

    # Sample all finite BF16 exponents and tie cases in homogeneous blocks.
    # Combine heterogeneous orders of magnitude in a second comparison.
    positive = torch.arange(0x7F80, dtype=torch.int16).view(torch.bfloat16)
    finite = torch.cat((positive, -positive))
    ordered = finite.reshape(-1, 64).npu()
    mixed = finite[torch.randperm(finite.numel(), generator=torch.Generator().manual_seed(0))].reshape(-1, 64).npu()
    for hif4, reference in ((True, hif4_qdq), (False, mxfp8_qdq)):
        for name, values in (("ordered", ordered), ("mixed", mixed)):
            expected = reference(values)
            candidate = activation_qdq(values, mxfp8_tables=None if hif4 else tables)
            equal = (expected == candidate) | (expected.isnan() & candidate.isnan())
            exponents = (values.view(torch.int16).to(torch.int32) & 0x7F80) >> 7
            mismatch = Counter(exponents[~equal].cpu().tolist())
            examples = torch.stack((values[~equal], expected[~equal], candidate[~equal]), dim=1)[:8]
            print(
                json.dumps(
                    {
                        "edge_case": name,
                        "hif4": hif4,
                        "equal": int(equal.sum()),
                        "elements": equal.numel(),
                        "exponents_different": dict(sorted(mismatch.items())),
                        "examples": examples.cpu().float().tolist(),
                    }
                ),
                flush=True,
            )


def benchmark_full_decode_ops(device):
    batch = 24
    starts = torch.arange(batch + 1, device=device, dtype=torch.int32)
    head, pool, hidden = 128, 4, 4096
    tokens = torch.randn(batch, hidden, device=device, dtype=torch.bfloat16)
    key, gate = [torch.randn(head, hidden, device=device, dtype=torch.bfloat16) for _ in range(2)]
    ape = torch.randn(pool, head, device=device)
    original_state = torch.randn(1 + 2 * batch, pool, 2 * head, device=device)
    requests = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    table = torch.stack((requests, requests + batch), dim=1)
    offsets = (requests + 1) % pool
    kwargs = {"norm_weight": None, "norm_bias": None, "cmp_ratio": pool, "norm_eps": 1e-6}

    def keypool(op):
        state = original_state.clone()
        pooled = op(tokens, key, gate, ape, state, table, offsets, cu_seqlens=starts, **kwargs)
        return pooled, state

    def compare_keypool(expected, actual):
        torch.testing.assert_close(actual[0][: expected[0].shape[0]], expected[0], rtol=0, atol=0)
        for row, offset in enumerate(offsets.tolist(), start=1):
            if offset < pool - 1:
                torch.testing.assert_close(actual[1][row, : offset + 1], expected[1][row, : offset + 1], rtol=0, atol=0)

    measure(
        "full_decode_keypool",
        lambda: keypool(_keypool_reference),
        lambda: keypool(_keypool_decode),
        compare=compare_keypool,
    )
    active = 72
    for outputs, inputs in ((1024, 4096), (4096, 512)):
        ids = torch.arange(active, device=device, dtype=torch.int64)
        counts = torch.full_like(ids, 2)
        counts[::9] = 0
        raw = torch.randn(active, outputs, inputs, device=device, dtype=torch.bfloat16)
        payload, scales = hif4_pack(raw)
        del raw
        target = torch.empty((active, inputs, outputs), dtype=torch.bfloat16, device=device)
        target.zero_()
        old = lambda: unpack_experts(payload, scales, ids, target.dtype, counts=counts, result=target)
        expected = old().clone()
        for rows, columns in ((16, 256), (32, 256), (32, 512), (64, 256)):
            got = torch.zeros_like(target)

            def candidate():
                return unpack_experts_coalesced(payload, scales, ids, counts, got, rows, columns)

            measure(
                f"full_decode_unpack_{outputs}_{rows}x{columns}",
                old,
                candidate,
                compare=lambda _, actual: torch.testing.assert_close(actual, expected, rtol=0, atol=0),
            )


def main():
    torch.npu.set_device(0)
    torch.manual_seed(71)
    device = "npu:0"
    if "--probe-hif4-antiquant" in sys.argv:
        probe_hif4_antiquant()
        return
    if "--probe-packed-expert-matmul" in sys.argv:
        probe_packed_expert_matmul(
            sys.argv[sys.argv.index("--probe-packed-expert-matmul") + 1],
            layouts="--unpack-layouts" in sys.argv,
            narrow="--narrow" in sys.argv,
            byte_pairs="--byte-pairs" in sys.argv,
        )
        return
    if "--probe-activation-qdq" in sys.argv:
        probe_activation_qdq(sys.argv[sys.argv.index("--probe-activation-qdq") + 1])
        return
    if "--full-decode-ops" in sys.argv:
        benchmark_full_decode_ops(device)
        return

    def rand(*shape):
        return torch.randn(*shape, device=device).bfloat16()

    for label, outputs, inputs in (("gate_up", 1024, 4096), ("down", 4096, 512)):
        experts = 32
        raw = rand(experts, outputs, inputs)
        payload, scales = hif4_pack(raw)
        del raw
        chosen = torch.tensor([i for i in range(experts) if i % 4 != 0], dtype=torch.int64, device=device)

        def reference_unpack():
            return unpack_hif4(payload[chosen], scales[chosen]).transpose(1, 2).contiguous()

        measure(
            f"hiF4_unpack_{label}", reference_unpack, lambda: unpack_experts(payload, scales, chosen, torch.bfloat16)
        )
        activation = rand(3 * chosen.numel(), inputs)
        metadata = SimpleNamespace(
            group_list=torch.tensor([0 if i % 4 == 0 else 3 for i in range(experts)], device=device),
            group_list_type=1,
        )
        measure(
            f"hiF4_routed_gmm_{label}",
            _grouped_matmul,
            lambda *a: _grouped_matmul(*a, fused=True),
            metadata,
            activation,
            payload,
            scales,
        )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
