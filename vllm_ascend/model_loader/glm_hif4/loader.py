# SPDX-License-Identifier: Apache-2.0
"""Load packed routed weights and yield BF16 tensors to the base model."""

import time

from vllm.model_executor.model_loader.default_loader import DefaultModelLoader


class GlmHiF4ModelLoader(DefaultModelLoader):
    def download_model(self, model_config):
        from .package import resolve_package

        resolve_package(model_config.model, require_artifacts=True)

    def get_all_weights(self, model_config, model):
        from .runtime import iter_weights

        self.counter_before_loading_weights = time.perf_counter()
        yield from iter_weights(model_config, model)
