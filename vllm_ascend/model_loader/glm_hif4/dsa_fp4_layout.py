# SPDX-License-Identifier: Apache-2.0
"""Keep GLM's scheduler and Ascend runner on the same packed FP4 page geometry."""

import math
from dataclasses import dataclass

import torch
from vllm.logger import init_logger
from vllm.model_executor.models import ModelRegistry
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec

logger = init_logger(__name__)
KERNEL_BLOCK = 128
FP4_ROW_BYTES = 320


@dataclass(frozen=True, kw_only=True)
class GlmFp4MainCacheSpec(AscendMLAAttentionSpec):
    @property
    def uses_packed_sfa_main_cache(self):
        return True

    @property
    def supports_single_raw_backing(self):
        return False


def align_packed_glm(config):
    model, cache = config.model_config, config.cache_config
    if (
        cache.cache_dtype != "auto"
        or cache.enable_prefix_caching
        or cache.mamba_cache_mode != "none"
        or config.kv_transfer_config is not None
        or config.speculative_config is not None
        or config.parallel_config.prefill_context_parallel_size != 1
        or config.parallel_config.decode_context_parallel_size != 1
    ):
        raise ValueError("GLM FP4 cache requires the local non-speculative, non-prefix-cached validation setup")
    model_cls, _ = ModelRegistry.resolve_model_cls(model.architecture, model_config=model)
    shapes = model_cls.get_mamba_state_shape_from_config(config)
    dtypes = model_cls.get_mamba_state_dtype_from_config(config)
    recurrent_bytes = sum(math.prod(shape) * get_dtype_size(dtype) for shape, dtype in zip(shapes, dtypes, strict=True))
    alignment = math.lcm(KERNEL_BLOCK, model.hf_text_config.index_kpool * 16)
    block = alignment * cdiv(max(cache.block_size or 0, cdiv(recurrent_bytes, FP4_ROW_BYTES)), alignment)
    page_bytes = block * FP4_ROW_BYTES
    cache.block_size = block
    cache.mamba_block_size = model.max_model_len
    cache.mamba_page_size_padded = page_bytes
    logger.info(
        "GLM FP4 cache block=%d kernel_block=%d page_bytes=%d recurrent_bytes=%d",
        block,
        KERNEL_BLOCK,
        page_bytes,
        recurrent_bytes,
    )


def packed_dsa_spec(config, values):
    if values["block_size"] != config.cache_config.block_size:
        raise RuntimeError("GLM FP4 cache spec and scheduler block sizes differ")
    values.update(head_size=FP4_ROW_BYTES, dtype=torch.uint8, page_size_padded=None)
    packed = GlmFp4MainCacheSpec(**values)
    if packed.page_size_bytes != config.cache_config.mamba_page_size_padded:
        raise RuntimeError("GLM FP4 cache and recurrent page sizes differ")
    return packed
