# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.model_loader.hifp4.loader import validate_recipe


def test_shared_expert_must_be_mxfp8():
    prefix = "model.language_model.layers.0.mlp."
    tags = {"lm_head.weight": "FLOAT", prefix + "gate.weight": "FLOAT", prefix + "shared_expert_gate.weight": "FLOAT"}
    tags[prefix + "shared_expert.gate_proj.weight"] = "W4A4_HIFP4"
    with pytest.raises(ValueError, match=r"Expected W8A8_MXFP8 for .*shared_expert.gate_proj.weight"):
        validate_recipe(tags, ["full_attention"], 1)


def test_shared_expert_inputs_use_dynamic_mxfp8_and_routing_gates_keep_their_inputs():
    pytest.importorskip("msmodelslim.core.dtype_ops.hifp4_ops")
    from msmodelslim.core.dtype_ops.mxfp8_ops import Mxfp8

    from vllm_ascend.model_loader.hifp4.runtime import enable_qdq

    def identity():
        return torch.nn.Identity()

    shared = SimpleNamespace(gate_up_proj=identity(), down_proj=identity())
    method = SimpleNamespace(apply_gmm1=identity(), apply_gmm2=identity())
    experts = SimpleNamespace(routed_experts=SimpleNamespace(quant_method=method))
    mlp = SimpleNamespace(experts=experts, gate=identity(), shared_expert=shared, shared_expert_gate=identity())
    attn = SimpleNamespace(in_proj_qkvz=identity(), in_proj_ba=identity(), out_proj=identity())
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=mlp, linear_attn=attn)]))
    )
    enable_qdq(model)
    x = torch.linspace(-3, 3, 64, dtype=torch.bfloat16)
    expected = Mxfp8.dequantize_sym(*Mxfp8.quantize_dynamic_sym(x.float())).to(x.dtype)
    assert not torch.equal(x, expected)
    for projection in (shared.gate_up_proj, shared.down_proj):
        assert torch.equal(projection(x), expected)
    assert torch.equal(mlp.gate(x), x)
    assert torch.equal(mlp.shared_expert_gate(x), x)
