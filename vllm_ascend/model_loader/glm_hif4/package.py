# SPDX-License-Identifier: Apache-2.0
"""Resolve ModelSlim exports and the explicit paths used by diagnostic scripts."""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from . import LOAD_FORMAT

WORK = Path(os.environ.get("GLM_HIF4_WORK_DIR", Path.cwd()))
_MANIFEST = "glm_hif4_manifest.json"
_HIGPTQ_AUDIT = "higptq-replay-audit.json"
_SWEEP_AUDIT = "sweep-audit.json"


@dataclass(frozen=True)
class Artifacts:
    source: Path
    experts: Path
    mxfp8: Path
    factors: Path | None
    stage: str | None = None
    source_hash: str | None = None
    factors_hash: str | None = None
    ascendv1: Path | None = None


def resolve_package(model, *, require_artifacts=False):
    root = Path(model).resolve()
    manifest_path = root / _MANIFEST
    audit_path = root / _HIGPTQ_AUDIT
    if (root / _SWEEP_AUDIT).is_file():
        if audit_path.is_file() or manifest_path.is_file():
            raise ValueError(f"Ambiguous Sweep / legacy checkpoint in {root}")
        audit = json.loads((root / _SWEEP_AUDIT).read_bytes())
        if audit.get("method") != "hif4_sweep" or audit.get("fallbacks") != 0:
            raise ValueError(f"Expected a completed hif4_sweep export in {root}")
        source = Path(os.environ.get("GLM_HIF4_SOURCE_MODEL", root))
        result = Artifacts(
            source,
            root,
            root,
            None,
            "hif4_sweep",
            audit["source_index_sha256"],
            ascendv1=root,
        )
    elif audit_path.is_file():
        audit = json.loads(audit_path.read_bytes())
        source = Path(os.environ.get("GLM_HIF4_SOURCE_MODEL", root))
        factors = Path(os.environ.get("GLM_HIF4_INDEXER_FACTORS", root / "indexer-factors.pt"))
        result = Artifacts(
            source,
            root,
            root,
            factors,
            "higptq",
            audit["source_index_sha256"],
            audit.get("indexer_factors_sha256"),
            ascendv1=root,
        )
    elif manifest_path.is_file():
        record = json.loads(manifest_path.read_bytes())
        stage = record["stage"]
        if record["version"] != 1 or stage not in ("direct_cast", "higptq"):
            raise ValueError(f"Unsupported GLM HiF4 export manifest: {manifest_path}")
        source = os.environ.get("GLM_HIF4_SOURCE_MODEL") or record["source"]
        factors = root / record["indexer_factors"] if stage == "higptq" else None
        factors_hash = record["indexer_factors_sha256"] if factors is not None else None
        result = Artifacts(
            Path(source),
            root / record["experts"],
            root / record["mxfp8"],
            factors,
            stage,
            record["source_index_sha256"],
            factors_hash,
        )
    else:
        factors = os.environ.get("GLM_HIF4_INDEXER_FACTORS")
        result = Artifacts(
            root,
            Path(os.environ.get("GLM_HIF4_EXPERT_DIR", WORK / "experts")),
            Path(os.environ.get("GLM_HIF4_MXFP8_DIR", WORK / "mxfp8")),
            Path(factors) if factors else None,
        )
    if require_artifacts:
        paths = [result.source / "model.safetensors.index.json"]
        if result.ascendv1 is None:
            paths.extend((result.experts / "manifest.json", result.mxfp8 / "manifest.json"))
        else:
            paths.append(root / "quant_model_description.json")
            if result.stage == "hif4_sweep":
                paths.append(root / "quant_model_weights.safetensors.index.json")
        if result.factors is not None:
            paths.append(result.factors)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"GLM HiF4 artifact missing: {path}")
    return result


def use_compact_dsa(model):
    root = Path(model)
    return (
        (root / _MANIFEST).is_file()
        or (root / _SWEEP_AUDIT).is_file()
        or (root / _HIGPTQ_AUDIT).is_file()
        or os.environ.get("GLM_HIF4_NATIVE_DSA_FP4") == "compact"
    )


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
        and use_compact_dsa(model.model)
    )


def apply_package_environment(artifacts):
    if artifacts.stage is None:
        return
    os.environ["GLM_HIF4_FINAL_PROFILE"] = "1"
    os.environ["GLM_HIF4_NATIVE_DSA_FP4"] = "compact"
    if artifacts.factors is not None:
        if (
            artifacts.factors_hash is not None
            and hashlib.sha256(artifacts.factors.read_bytes()).hexdigest() != artifacts.factors_hash
        ):
            raise ValueError("Lightning Indexer HiGPTQ factors do not match the export manifest")
        os.environ["GLM_HIF4_INDEXER_FACTORS"] = str(artifacts.factors)
    else:
        os.environ.pop("GLM_HIF4_INDEXER_FACTORS", None)
