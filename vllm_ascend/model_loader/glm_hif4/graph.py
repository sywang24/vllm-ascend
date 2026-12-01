# SPDX-License-Identifier: Apache-2.0
"""Breakable ACL graphs for the GLM numerical simulator."""

import os


def engine_options(capture_sizes, *, full_decode=False):
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0" if full_decode else "1"
    os.environ["GLM_HIF4_FULL_DECODE"] = "1" if full_decode else "0"
    return {
        "enforce_eager": False,
        "compilation_config": {
            "mode": 0,
            **(
                {"cudagraph_mode": "FULL_DECODE_ONLY", "decode_cudagraph_capture_request_sizes": capture_sizes}
                if full_decode
                else {"cudagraph_mode": "PIECEWISE", "cudagraph_capture_sizes": capture_sizes}
            ),
        },
        "additional_config": {"ascend_compilation_config": {"enable_npugraph_ex": False}},
    }


def full_decode_active():
    if os.environ.get("GLM_HIF4_FULL_DECODE") != "1":
        return False
    import torch

    # V2 runs the model with runtime mode NONE inside the full capture.
    return torch.npu.is_current_stream_capturing()


def install_full_decode_counters(counts):
    from vllm.config import CUDAGraphMode

    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

    capture = ModelAclGraphManager.capture
    replay = ModelAclGraphManager.run_fullgraph

    def capture_full(self, *args, **kwargs):
        result = capture(self, *args, **kwargs)
        full_graphs = sum(desc.cg_mode == CUDAGraphMode.FULL for desc in self.graphs)
        counts["acl_captured_descriptors"] += full_graphs
        counts["acl_captured_segments"] += full_graphs
        return result

    def replay_full(self, desc):
        result = replay(self, desc)
        counts["acl_replays"] += 1
        counts["acl_replayed_segments"] += 1
        counts[f"acl_replays_tokens_{desc.num_tokens}"] += 1
        return result

    ModelAclGraphManager.capture = capture_full
    ModelAclGraphManager.run_fullgraph = replay_full


def install_graph_boundaries(counts):
    import torch
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture, eager_break_during_capture

    from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
    from vllm_ascend.models.glm5next.attention import Glm5NextMLAAttention
    from vllm_ascend.models.glm5next.model import Glm5NextMoE

    # Expert selection and the KPool reference read device data on the host.
    # Keep their outputs in graph-owned buffers while rerunning their Python
    # forwards with the current request metadata at each replay.
    def split(forward, label):
        @eager_break_during_capture
        def run(self, x, output, *args, **kwargs):
            counts[f"acl_eager_{label}"] += 1
            output.copy_(forward(self, x, *args, **kwargs))

        def wrapped(self, hidden_states, *args, **kwargs):
            if not BreakableCUDAGraphCapture.is_active():
                return forward(self, hidden_states, *args, **kwargs)
            output = torch.empty_like(hidden_states)
            run(self, hidden_states, output, *args, **kwargs)
            return output

        return wrapped

    Glm5NextMoE.forward = split(Glm5NextMoE.forward, "moe")
    Glm5NextMLAAttention.forward = split(Glm5NextMLAAttention.forward, "dsa")

    original_capture = BreakableACLGraphWrapper._capture
    original_replay = BreakableACLGraphWrapper._replay

    def capture(self, entry, args, kwargs):
        result = original_capture(self, entry, args, kwargs)
        counts["acl_captured_descriptors"] += 1
        counts["acl_captured_segments"] += entry.capture.num_graphs
        counts["acl_captured_eager_breaks"] += entry.capture.num_eager_breaks
        return result

    def replay(self, entry, args, kwargs):
        result = original_replay(self, entry, args, kwargs)
        counts["acl_replays"] += 1
        counts["acl_replayed_segments"] += entry.capture.num_graphs
        counts[f"acl_replays_tokens_{entry.batch_descriptor.num_tokens}"] += 1
        return result

    BreakableACLGraphWrapper._capture = capture
    BreakableACLGraphWrapper._replay = replay
