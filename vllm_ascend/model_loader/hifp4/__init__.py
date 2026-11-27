# SPDX-License-Identifier: Apache-2.0


def register_hifp4_loader():
    from vllm.model_executor.model_loader import register_model_loader

    from .loader import HiFP4ModelLoader

    register_model_loader("ascend_hifp4_bf16")(HiFP4ModelLoader)
