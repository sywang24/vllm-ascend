# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual GLM prefill/decode path with its first four layers."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from evaluate import DATA, MODEL, make_prompt, step_finished, submit_requests
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind

from vllm_ascend.model_loader.glm_hif4.graph import engine_options
from vllm_ascend.model_loader.glm_hif4.package import WORK, apply_package_environment, resolve_package
from vllm_ascend.model_loader.glm_hif4.runtime import use_final_profile


def main():
    origin = Path(MODEL)
    artifacts = resolve_package(origin, require_artifacts=True)
    apply_package_environment(artifacts)
    mode = os.environ.get("GLM_HIF4_NATIVE_DSA_FP4")
    compact = mode == "compact"
    tp = 4 if "--tp4" in sys.argv else 1
    tokenizer = AutoTokenizer.from_pretrained(origin, local_files_only=True)
    with DATA.open(encoding="utf-8") as source:
        prompts = [make_prompt(json.loads(next(source)), tokenizer, thinking=True) for _ in range(2)]
    full_decode = "--full-decode" in sys.argv
    graph = full_decode or "--graph" in sys.argv
    with TemporaryDirectory(prefix="diagnostic-model-", dir=WORK) as directory:
        model = Path(directory)
        for source in origin.iterdir():
            if source.name != "config.json":
                (model / source.name).symlink_to(source)
        config = json.loads((origin / "config.json").read_text())
        text = config["text_config"]
        text["num_hidden_layers"] = 4
        for key in ("layer_types", "indexer_types", "mlp_layer_types"):
            text[key] = text[key][:4]
        text["num_nextn_predict_layers"] = 0
        (model / "config.json").write_text(json.dumps(config))
        llm = LLM(
            model=str(model),
            dtype="bfloat16",
            language_model_only=True,
            tensor_parallel_size=tp,
            worker_cls="vllm_ascend.model_loader.glm_hif4.runtime.GlmHiF4Worker",
            load_format="glm_hif4_tp4",
            enable_prefix_caching=False,
            max_model_len=16384 if compact else 8192,
            max_num_seqs=2,
            max_num_batched_tokens=256,
            kv_cache_memory_bytes=3 * 1024**3,
            gpu_memory_utilization=0.35,
            **(engine_options([1, 2], full_decode=full_decode) if graph else {"enforce_eager": True}),
        )
        before = llm.collective_rpc("glm_hif4_coverage")
        engine = llm.llm_engine
        requests = {f"diagnostic-{i}": (i, prompt) for i, prompt in enumerate(prompts)}
        sampling = SamplingParams(
            temperature=0, min_tokens=8, max_tokens=8, ignore_eos=True, output_kind=RequestOutputKind.FINAL_ONLY
        )
        start = perf_counter()
        submit_requests(engine, requests, sampling)
        outputs = {}
        while engine.has_unfinished_requests():
            outputs.update(step_finished(engine, requests))
        elapsed = perf_counter() - start
        after = llm.collective_rpc("glm_hif4_coverage")
        assert not requests and len(outputs) == len(prompts)
        ids = [outputs[i].outputs[0].token_ids for i in range(len(prompts))]
        assert all(len(tokens) == 8 for tokens in ids)
        checks = (
            "hif4_gmm1",
            "hif4_gmm2",
            "mxfp8_linear_activations",
            "native_kda_projection_calls",
            "mxfp8_absorbed_k_activations",
            "mxfp8_absorbed_v_activations",
            "dsa_mla_cache_rows",
            "dsa_indexer_pooled_rows",
            "dsa_indexer_tail_rows",
        )
        if use_final_profile():
            checks += ("indexer_a4_queries", "indexer_c4_pool_rows", "indexer_c4_tail_rows")
            if os.environ.get("GLM_HIF4_INDEXER_FACTORS"):
                checks += ("indexer_higptq_pool_rows", "indexer_higptq_tail_rows")
        else:
            checks += ("mxfp8_lm_head_activations",)
        if mode in ("1", "compact"):
            checks += ("dsa_native_fp4_cache_rows", "dsa_native_fp4_attention_calls")
        for initial, last in zip(before, after, strict=True):
            assert all(last[x] > initial.get(x, 0) for x in checks), (initial, last)
            if graph:
                assert last["acl_captured_segments"] > 0 and last["acl_replays"] > initial.get("acl_replays", 0)
            if compact:
                assert last["dsa_native_fp4_physical_bytes_per_token"] == 320, last
        print("GLM integration prefill/decode coverage " + json.dumps(after), flush=True)
        print(json.dumps({"graph": graph, "elapsed": elapsed, "outputs": ids}), flush=True)


if __name__ == "__main__":
    main()
