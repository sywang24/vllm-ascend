# SPDX-License-Identifier: Apache-2.0
"""HiF4 QDQ and calibration for GLM's BF16 Lightning Indexer."""

import re
from collections import defaultdict
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch

GROUP = 64
HEAD_DIM = 128


@torch.no_grad()
def group_feedback(hessian, damping=0.01):
    """Precompute R_00^-1 R_01 for two consecutive 64-column groups."""
    if hessian.shape[-2:] != (HEAD_DIM, HEAD_DIM) or damping <= 0:
        raise ValueError("Expected 128-column Indexer Hessians and positive damping")
    hessian = hessian.double()
    hessian = (hessian + hessian.transpose(-1, -2)) * 0.5
    diagonal = hessian.diagonal(dim1=-2, dim2=-1)
    mean = diagonal.mean(dim=-1, keepdim=True)
    if not torch.isfinite(hessian).all() or (mean <= 0).any():
        raise ValueError("Each calibrated head requires finite, nonzero sensitivity")
    normalized = hessian / mean.unsqueeze(-1)
    normalized.diagonal(dim1=-2, dim2=-1).add_(damping)
    # With two groups, the inverse-Hessian Cholesky right solve is the
    # conditional quadratic minimum -H_01 H_11^-1. Solve that system directly.
    tail = torch.linalg.cholesky(normalized[..., GROUP:, GROUP:])
    cross = normalized[..., GROUP:, :GROUP]
    return -torch.cholesky_solve(cross, tail).transpose(-1, -2).contiguous().float()


@torch.no_grad()
def quantize_rows(rows, feedback, qdq: Callable):
    """Apply group feedback to dynamic rows with aligned 64-value HiF4 groups."""
    if rows.shape[-1] != HEAD_DIM or feedback.shape[-2:] != (GROUP, GROUP):
        raise ValueError("Expected two HiF4 groups and their fitted feedback")
    left, right = rows.float().split(GROUP, dim=-1)
    quantized_left = qdq(left)
    corrected_right = right - (left - quantized_left) @ feedback
    return torch.cat((quantized_left, qdq(corrected_right)), dim=-1).to(rows.dtype)


def _score_rows(query, weights, keys):
    dots = torch.einsum("phd,pkd->phk", query, keys)
    return (dots.relu() * weights.unsqueeze(-1)).sum(dim=1)


class IndexerCalibration:
    def __init__(self, rows_per_layer=1024):
        self.split = None
        self.limit = rows_per_layer
        self.entries = defaultdict(list)
        self.counts = defaultdict(int)

    def observe(self, layer, query, weights, raw_keys, mixing):
        stage = layer, self.split
        if self.split is None or self.counts[stage] >= self.limit:
            return
        # All chosen pools precede this query. Keep a small set from each context.
        indices = torch.linspace(0, raw_keys.shape[0] - 1, 16, device="cpu").long().unique()
        indices = indices.to(raw_keys.device)
        raw_keys = raw_keys.index_select(0, indices)
        mixing = mixing.index_select(0, indices)
        self.entries[stage].append(
            (query.float().cpu(), weights.float().cpu(), raw_keys.float().cpu(), mixing.float().cpu())
        )
        self.counts[stage] += raw_keys.shape[0]

    def fit(self, qdq, layers):
        def cache_qdq(value):
            return qdq(value).bfloat16().float()

        factors, metrics = {}, {}
        for layer in layers:
            training = self.entries[layer, "calibration"]
            heldout = self.entries[layer, "heldout"]
            if not training or not heldout:
                raise RuntimeError(f"Indexer layer {layer} needs both calibration and held-out pools")
            pooled_hessian = torch.zeros(HEAD_DIM, HEAD_DIM, dtype=torch.float64)
            tail_hessian = torch.zeros_like(pooled_hessian)
            for query, weights, keys, mixing in training:
                query = cache_qdq(query)
                pooled = (keys * mixing).sum(dim=1)
                active = (query @ pooled.T > 0).float()
                # The derivative of weighted ReLU(QK) through pooling is scaled
                # elementwise by each contributor's actual softmax mixing weight.
                slope = ((active * weights[:, None]).T @ query).double()
                raw_slope = (slope[:, None, :] * mixing.double()).flatten(0, 1)
                pooled_hessian.addmm_(slope.T, slope)
                tail_hessian.addmm_(raw_slope.T, raw_slope)
            pool_factor = group_feedback(pooled_hessian)
            tail_factor = group_feedback(tail_hessian)
            factors[str(layer)] = {"pool": pool_factor, "tail": tail_factor}
            energy = {"reference": 0.0, "direct": 0.0, "higptq": 0.0}
            overlaps = {"direct": 0.0, "higptq": 0.0}
            for query, weights, keys, mixing in heldout:
                expected = _score_rows(query[None], weights[None], (keys * mixing).sum(dim=1)[None])[0]
                query = cache_qdq(query)
                direct = cache_qdq((cache_qdq(keys) * mixing).sum(dim=1))
                compensated = quantize_rows(keys, tail_factor, qdq)
                compensated = quantize_rows((compensated.bfloat16().float() * mixing).sum(dim=1), pool_factor, qdq)
                compensated = compensated.bfloat16().float()
                k = min(4, keys.shape[0])
                target = expected.topk(k).indices
                energy["reference"] += expected.square().sum().item()
                for method, cache in (("direct", direct), ("higptq", compensated)):
                    actual = _score_rows(query[None], weights[None], cache[None])[0]
                    energy[method] += (actual - expected).square().sum().item()
                    overlaps[method] += torch.isin(actual.topk(k).indices, target).float().mean().item()
            if energy["reference"] <= 0:
                raise RuntimeError(f"Indexer layer {layer} has no held-out score energy")
            metrics[str(layer)] = {
                "calibration_pools": self.counts[layer, "calibration"],
                "heldout_pools": self.counts[layer, "heldout"],
                **{f"{method}_nmse": energy[method] / energy["reference"] for method in overlaps},
                **{f"{method}_topk_overlap": overlaps[method] / len(heldout) for method in overlaps},
            }
        return factors, metrics


class IndexerQDQ:
    def __init__(self, qdq, counts, factors_path: Path | None = None, calibration=None):
        self.qdq = qdq
        self.counts = counts
        self.calibration = calibration
        self.factors = None
        if factors_path:
            saved = torch.load(factors_path, map_location="cpu", weights_only=True)
            device = torch.device("npu", torch.npu.current_device())
            self.factors = {
                layer: {part: matrix.to(device) for part, matrix in factors.items()} for layer, factors in saved.items()
            }

    def bind(self, backend, reference, decode, full_decode_active):
        layer = int(re.search(r"\.layers\.(\d+)\.", backend.k_cache.prefix)[1])
        original_forward = backend._forward_cann
        original_prepare = backend._prepare_keypool_state
        original_write = backend._write_keypool_caches
        observation = None

        if self.factors is not None and str(layer) not in self.factors:
            raise ValueError(f"HiGPTQ factors missing for Indexer layer {layer}")

        def c4(value, part):
            if not value.numel():
                return value
            self.counts[f"indexer_c4_{part}_rows"] += value.numel() // value.shape[-1]
            if self.factors is None:
                return self.qdq(value).bfloat16().to(value.dtype)
            self.counts[f"indexer_higptq_{part}_rows"] += value.numel() // value.shape[-1]
            return quantize_rows(value, self.factors[str(layer)][part], self.qdq).bfloat16().to(value.dtype)

        def observe(query_row, keys, mixing):
            if observation is not None:
                query, weights = observation
                self.calibration.observe(layer, query[query_row], weights[query_row], keys, mixing)

        def pooling(*args, **kwargs):
            operation = decode if full_decode_active() else reference
            if self.calibration is not None and not full_decode_active():
                kwargs["observe"] = observe
            return operation(
                *args,
                **kwargs,
                tail_qdq=partial(c4, part="tail"),
                pool_qdq=partial(c4, part="pool"),
                gate_qdq=lambda value: value,
            )

        def forward(hidden, query, weights, cache, tail, *args, **kwargs):
            nonlocal observation
            if cache.dtype != torch.bfloat16:
                raise TypeError("HiF4 Indexer requires a BF16 pooled cache")
            if query is not None:
                if self.calibration is not None and self.calibration.split is not None:
                    observation = query, weights
                self.counts["indexer_a4_queries"] += query.shape[0]
                query = self.qdq(query)
            try:
                return original_forward(hidden, query, weights, cache, tail, *args, **kwargs)
            finally:
                observation = None

        def prepare(tail, starts, metadata, pool):
            state = original_prepare(tail, starts, metadata, pool)
            width = backend.head_dim
            history = state[1 : starts.numel() + 1]
            # The native page geometry is shared with the model's other caches.
            # Store BF16 K in the first half of its reserved FP32 lane, followed
            # by the original FP32 gate lane. Only active tail rows are unpacked.
            history[..., :width].copy_(history.view(torch.bfloat16)[..., :width].float())
            return state

        def write(tail, cache, key, gate, pooled, metadata, tail_metadata, state, **kwargs):
            if key is not None or gate is not None:
                raise ValueError("HiF4 Indexer cache expects non-speculative execution")
            width = backend.head_dim
            state.view(torch.bfloat16)[..., :width].copy_(state[..., :width].bfloat16())
            return original_write(tail, cache, key, gate, pooled, metadata, tail_metadata, state, **kwargs)

        backend._forward_cann = forward
        backend._prepare_keypool_state = prepare
        backend._write_keypool_caches = write
        backend._key_pool = pooling
