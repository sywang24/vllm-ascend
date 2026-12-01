# SPDX-License-Identifier: Apache-2.0
"""Compare numerical simulation primitives with the pinned reference on NPU."""

import json
from types import SimpleNamespace

import torch
import torch_npu
from evaluate import DATA, MODEL, make_prompt
from msmodelslim.core.dtype_ops.hifp4_ops import hif4_pack, hif4_unpack
from safetensors import safe_open
from transformers import AutoTokenizer

from vllm_ascend.model_loader.glm_hif4.package import resolve_package
from vllm_ascend.model_loader.glm_hif4.runtime import (
    _grouped_matmul,
    _keypool_reference,
    hif4_qdq,
    mxfp4_qdq,
    mxfp8_qdq,
    unpack_hif4,
)


def main():
    torch.npu.set_device(0)
    torch.manual_seed(8)
    device = "npu:0"
    artifacts = resolve_package(MODEL, require_artifacts=True)
    manifest = json.loads((artifacts.experts / "manifest.json").read_bytes())["weight_map"]
    name = "model.language_model.layers.3.mlp.experts.0.down_proj.weight"
    with safe_open(artifacts.experts / manifest[name], framework="pt") as packed_source:
        payload = packed_source.get_slice(name)[:128, :256]
        metadata = packed_source.get_slice(name + "_scale")[:128, :8, :]
    expected = hif4_unpack(payload.contiguous(), metadata.contiguous()).bfloat16()
    got = unpack_hif4(payload.to(device), metadata.to(device)).cpu()
    assert torch.equal(expected, got)
    print("ModelSlim NPU weight decode matches CPU reference", flush=True)

    dense = torch.randn(3, 128, 512).bfloat16()
    packed, scales = zip(*(hif4_pack(w) for w in dense))
    packed = torch.stack(packed).to(device)
    scales = torch.stack(scales).to(device)
    x = torch.randn(5, 512).bfloat16().to(device)
    inputs = SimpleNamespace(group_list=torch.tensor([2, 0, 3], device=device), group_list_type=1)
    actual = _grouped_matmul(inputs, x, packed, scales)
    dequant = torch.stack([hif4_unpack(p.cpu(), m.cpu()).bfloat16() for p, m in zip(packed, scales)])
    reference = torch_npu.npu_grouped_matmul(
        x=[hif4_qdq(x)],
        weight=[dequant.to(device).transpose(1, 2).contiguous()],
        split_item=2,
        group_list_type=1,
        group_type=0,
        group_list=inputs.group_list,
    )[0]
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    print("HiF4 routed GMM matches reference with a zero-token expert", flush=True)

    for quantize in (hif4_qdq, mxfp4_qdq, mxfp8_qdq):
        inp = torch.randn(16, 64).bfloat16()
        torch.testing.assert_close(quantize(inp.to(device)).cpu(), quantize(inp), rtol=0, atol=0)
    print("HiF4, MXFP4, and MXFP8 NPU QDQ match CPU reference", flush=True)

    hidden = torch.randn(7, 64, device=device).bfloat16()
    key, gate = [torch.randn(128, 64, device=device).bfloat16() for _ in range(2)]
    ape = torch.randn(4, 128, device=device)
    state = torch.zeros(3, 4, 256, device=device)
    table = torch.tensor([[1, 2, 2]], device=device)
    kwargs = dict(norm_weight=None, norm_bias=None, cmp_ratio=4, norm_eps=1e-6)
    combined = _keypool_reference(hidden, key, gate, ape, state, table, [0], cu_seqlens=[0, 7], **kwargs)
    tail = state[2, :3].clone()
    state.zero_()
    prefix = _keypool_reference(hidden[:3], key, gate, ape, state, table, [0], cu_seqlens=[0, 3], **kwargs)
    split = _keypool_reference(hidden[3:], key, gate, ape, state, table, [3], cu_seqlens=[0, 4], **kwargs)
    assert prefix.shape[0] == 0
    torch.testing.assert_close(combined, split, rtol=0, atol=0)
    torch.testing.assert_close(tail, state[2, :3], rtol=0, atol=0)
    print("DSA KPool C4 carries identical compressed and tail caches across a chunk split", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    with DATA.open(encoding="utf-8") as dataset:
        prompt = make_prompt(json.loads(next(dataset)), tokenizer)
    print(
        f"GPQA prompt parsed {len(prompt['prompt_token_ids'])} tokens; suffix "
        f"{tokenizer.decode(prompt['prompt_token_ids'][-8:])!r}",
        flush=True,
    )


if __name__ == "__main__":
    main()
