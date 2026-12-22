# SPDX-License-Identifier: Apache-2.0
"""Validate the full multimodal GLM-5.3-Flash Sweep package."""

import hashlib
import json
import os
from pathlib import Path

from . import LOAD_FORMAT

NUM_LAYERS = 45
DENSE_LAYERS = 3
EXPERTS_PER_LAYER = 288
_SWEEP_AUDIT = "sweep-audit.json"
_EXPERT_PROJECTIONS = (NUM_LAYERS - DENSE_LAYERS) * EXPERTS_PER_LAYER * 3


def resolve_package(model_config):
    """Verify the export before using its weights or the original model index."""
    if model_config.hf_text_config.num_hidden_layers != NUM_LAYERS:
        raise ValueError(f"GLM Sweep requires the full {NUM_LAYERS}-layer model")
    mm = model_config.multimodal_config
    if mm is None or getattr(mm, "language_model_only", False):
        raise ValueError("GLM Sweep requires the vision encoder")

    root = Path(model_config.model).resolve()
    if (root / "higptq-replay-audit.json").is_file() or (root / "glm_hif4_manifest.json").is_file():
        raise ValueError(f"Conflicting GLM export metadata in {root}")
    audit = json.loads((root / _SWEEP_AUDIT).read_bytes())
    if (
        audit.get("method") != "hif4_sweep"
        or audit.get("through") != NUM_LAYERS - 1
        or audit.get("projections") != _EXPERT_PROJECTIONS
        or audit.get("fallbacks") != 0
    ):
        raise ValueError(f"Expected a complete hif4_sweep export in {root}")

    source = os.environ.get("GLM_HIF4_SOURCE_MODEL")
    if not source:
        raise ValueError("Set GLM_HIF4_SOURCE_MODEL to the original GLM checkpoint directory")
    index = (Path(source) / "model.safetensors.index.json").read_bytes()
    if hashlib.sha256(index).hexdigest() != audit.get("source_index_sha256"):
        raise ValueError("The original GLM checkpoint fingerprint differs from the export package")
    for name, field in (
        ("quant_model_description.json", "description_sha256"),
        ("quant_model_weights.safetensors.index.json", "index_sha256"),
    ):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != audit.get(field):
            raise ValueError(f"{name} does not match the Sweep audit")
    return root, json.loads(index)["weight_map"]


def uses_glm_fp4_layout(config):
    if getattr(getattr(config, "load_config", None), "load_format", None) != LOAD_FORMAT:
        return False
    model = config.model_config
    text = getattr(model, "hf_text_config", None)
    return (
        text is not None
        and text.model_type in ("glm5_next", "glm5_next_text")
        and model.use_mla
        and text.kv_lora_rank == 512
        and text.qk_rope_head_dim == 0
        and text.index_kpool > 1
        and (Path(model.model) / _SWEEP_AUDIT).is_file()
    )
