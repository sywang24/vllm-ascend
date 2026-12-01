# SPDX-License-Identifier: Apache-2.0
"""Register the opt-in GLM-5.3-Flash accuracy validation loader."""

LOAD_FORMAT = "glm_hif4_tp4"
WORKER_CLASS = "vllm_ascend.model_loader.glm_hif4.runtime.GlmHiF4Worker"


def register_glm_hif4_loader():
    from vllm.model_executor.model_loader import register_model_loader

    from .loader import GlmHiF4ModelLoader

    register_model_loader(LOAD_FORMAT)(GlmHiF4ModelLoader)
