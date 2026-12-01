# SPDX-License-Identifier: Apache-2.0
"""Evaluate the full GPQA Diamond and AIME 2026 splits on the GLM simulator."""

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt, tokens_input
from vllm.sampling_params import RequestOutputKind

from vllm_ascend.model_loader.glm_hif4.graph import engine_options
from vllm_ascend.model_loader.glm_hif4.package import WORK, apply_package_environment, resolve_package
from vllm_ascend.model_loader.glm_hif4.runtime import is_native_kda, native_kda_layers, use_final_profile

MODEL = os.environ.get("GLM_HIF4_MODEL", "/mnt/weight/GLM-5.3-Flash-BF16")
DATA = WORK / "data" / "gpqa_diamond.jsonl"
DATA_SHA256 = "4b4fc747aecebaf3d90199815c1222a158a1421553b0631349302e222e65bd61"
RESULTS = WORK / "results"
DECODE_TARGET_TOK_S = 100.0
DECODE_WARMUP_STEPS = 8
LETTERS = "ABCD"
END_THINK = "</think>"
ANSWER = re.compile(r"(?im)^\s*\**Answer\s*:\s*\**\s*\(?([A-D])\b")
BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}")
DATASETS = {
    "gpqa": ("GPQA Diamond", DATA, DATA_SHA256, 198),
    "aime2026": (
        "AIME 2026",
        WORK / "data" / "aime2026.matharena-10b4e45.jsonl",
        "8ba9eed9f2df8ccb5e06395e719dff1f52dc22d3f89983f5092edec51ac5ac5c",
        30,
    ),
}
AIME_REVISION = "10b4e45b7a503075d4da8a0d57916a4f06ce6bd2"


def write_json(path, value):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def make_prompt(row, tokenizer, *, thinking=False):
    question = row["question"].strip()
    if "options" in row:
        options = "\n".join(f"{letter}. {value.strip()}" for letter, value in zip(LETTERS, row["options"], strict=True))
        instruction = (
            "Think through the problem carefully. In your final response, end with 'Answer: X', "
            "where X is A, B, C, or D."
            if thinking
            else "Respond with only the letter A, B, C, or D."
        )
        text = f"Answer the following multiple-choice science question. {instruction}\n\n{question}\n\n{options}"
    else:
        text = (
            "Solve the following math problem. The answer is an integer from 0 to 999. "
            "Put your final answer in \\boxed{}.\n\n" + question
        )
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    if not rendered.endswith("<think>"):
        raise RuntimeError("Unexpected GLM generation prompt")
    ids = tokenizer.encode(rendered if thinking else rendered + END_THINK, add_special_tokens=False)
    return TokensPrompt(prompt_token_ids=ids)


def extract_answer(text, dataset="gpqa"):
    reasoning, delimiter, final = text.partition(END_THINK)
    if not delimiter:
        return None, False
    if dataset == "aime2026":
        boxes = BOXED.findall(final)
        boxed = boxes[-1].strip() if boxes else ""
        answer = int(boxed) if re.fullmatch(r"[0-9]{1,3}", boxed) else None
    else:
        answers = ANSWER.findall(final)
        answer = answers[-1].upper() if answers else None
    return answer, bool(reasoning.strip())


def read_dataset(dataset):
    title, path, digest, count = DATASETS[dataset]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{title} dataset hash differs")
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != count or len({row["source_id"] for row in rows}) != count:
        raise ValueError(f"Unexpected {title} question IDs or count")
    if dataset == "gpqa":
        valid = all(len(row["options"]) == 4 and row["answer"] in LETTERS for row in rows)
    else:
        valid = Counter(row["domain"] for row in rows) == {"AIME I": 15, "AIME II": 15} and all(
            type(row["answer"]) is int and 0 <= row["answer"] <= 999 for row in rows
        )
    if not valid:
        raise ValueError(f"Unexpected {title} question schema")
    return rows


def submit_requests(engine, requests, sampling):
    for request_id, (_, prompt) in requests.items():
        # add_request returns an internal ID. step reports the external ID
        # provided here, which also identifies the sample in our pending map.
        engine.add_request(request_id, tokens_input(prompt["prompt_token_ids"]), sampling)


def step_finished(engine, requests):
    for result in engine.step():
        if result.finished:
            row, prompt = requests.pop(result.request_id)
            aborted_before_prefill = (
                result.prompt_token_ids is None
                and result.outputs
                and all(output.finish_reason == "abort" for output in result.outputs)
            )
            if not aborted_before_prefill and prompt["prompt_token_ids"] != result.prompt_token_ids:
                raise RuntimeError(f"Unexpected prompt tokens for completed request {result.request_id}")
            yield row, result


def verify_graph(llm, prompts, before, results_dir=RESULTS):
    sampling = SamplingParams(
        temperature=0, min_tokens=8, max_tokens=8, ignore_eos=True, output_kind=RequestOutputKind.FINAL_ONLY
    )
    engine = llm.llm_engine
    requests = {f"graph-smoke-{i}": (i, prompt) for i, prompt in enumerate(prompts[:2])}
    start = time.monotonic()
    submit_requests(engine, requests, sampling)
    outputs = {}
    while engine.has_unfinished_requests():
        outputs.update(step_finished(engine, requests))
    elapsed = time.monotonic() - start
    if requests or len(outputs) != 2 or any(len(item.outputs[0].token_ids) != 8 for item in outputs.values()):
        raise RuntimeError("The TP4 graph verification did not generate 8 tokens for each prompt")
    after = llm.collective_rpc("glm_hif4_coverage")
    ranks = [
        {
            "rank": rank,
            "captured_descriptors": old.get("acl_captured_descriptors", 0),
            "captured_segments": old.get("acl_captured_segments", 0),
            "replays": new.get("acl_replays", 0) - old.get("acl_replays", 0),
            "replayed_segments": new.get("acl_replayed_segments", 0) - old.get("acl_replayed_segments", 0),
        }
        for rank, (old, new) in enumerate(zip(before, after, strict=True))
    ]
    if len(ranks) != 4 or any(min(item["captured_segments"], item["replayed_segments"]) <= 0 for item in ranks):
        raise RuntimeError(f"TP4 ACL graph capture or replay verification failed: {ranks}")
    report = {
        "mode": "ACL PIECEWISE",
        "seconds": elapsed,
        "ranks": ranks,
        "output_token_ids": [list(outputs[i].outputs[0].token_ids) for i in range(len(outputs))],
    }
    write_json(results_dir / "graph-verify.json", report)
    print("TP4 ACL graph verified " + json.dumps(report), flush=True)
    return after


def benchmark_full_decode(
    llm,
    prompts,
    batch,
    steps,
    max_output_tokens,
    max_batched_tokens,
    kv_cache_gib,
    *,
    temperature,
    top_p,
    seed,
    report_path,
    profile_dir=None,
    hash_tokens=False,
):
    engine = llm.llm_engine
    sampling = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        max_tokens=max_output_tokens,
        ignore_eos=True,
        skip_special_tokens=False,
        output_kind=RequestOutputKind.DELTA,
    )
    cohort = sorted(prompts, key=lambda prompt: len(prompt["prompt_token_ids"]))[:batch]
    requests = {f"decode-bench-{i}": (i, prompt) for i, prompt in enumerate(cohort)}
    if len(requests) != batch:
        raise ValueError(f"Benchmark requires {batch} prompts")
    submit_requests(engine, requests, sampling)
    generated = Counter()
    token_hashes = {key: hashlib.sha256() for key in requests} if hash_tokens else {}
    warmup_steps = 0
    measured_steps = 0
    start = None
    end = None
    before = None
    prefill_start = last_report = time.monotonic()
    key = f"acl_replays_tokens_{batch}"
    print(f"FULL_DECODE_ONLY batch={batch} prefill_ready=0/{batch}", flush=True)
    while engine.has_unfinished_requests():
        results = engine.step()
        now = time.monotonic()
        step_tokens = {result.request_id: len(result.outputs[0].token_ids) for result in results if result.outputs}
        if token_hashes:
            for result in results:
                if result.outputs:
                    token_hashes[result.request_id].update(
                        b"".join(token.to_bytes(4, "little") for token in result.outputs[0].token_ids),
                    )
        full_step = step_tokens.keys() == requests.keys() and all(
            n == 1 and generated[request_id] for request_id, n in step_tokens.items()
        )
        generated.update({request_id: n for request_id, n in step_tokens.items() if n > 0})
        if any(result.finished for result in results):
            raise RuntimeError(f"A benchmark request finished before {steps} full-batch decode steps")
        if start is None:
            warmup_steps = warmup_steps + 1 if full_step else 0
            if warmup_steps == DECODE_WARMUP_STEPS:
                before = llm.collective_rpc("glm_hif4_coverage")
                start = time.monotonic()
            if now - last_report >= 10 or start is not None:
                print(
                    f"FULL_DECODE_ONLY batch={batch} prefill_ready={len(generated)}/{batch} "
                    f"warmup_steps={warmup_steps}",
                    flush=True,
                )
                last_report = now
        elif full_step:
            measured_steps += 1
            end = now
            if now - last_report >= 5 or measured_steps == steps:
                print(
                    f"FULL_DECODE_ONLY batch={batch} timed_steps={measured_steps} "
                    f"decode={measured_steps * batch / (end - start):.2f} tok/s",
                    flush=True,
                )
                last_report = now
            if measured_steps == steps:
                break
        elif step_tokens:
            raise RuntimeError(f"Decode cohort changed during timing: {len(step_tokens)}/{batch} requests")
    if measured_steps != steps:
        raise RuntimeError(f"Decode benchmark timed {measured_steps}/{steps} full steps")
    try:
        after = llm.collective_rpc("glm_hif4_coverage")
        if profile_dir is not None:
            profile_steps = 4
            existing = set(profile_dir.iterdir())
            llm.start_profile(profile_prefix="glm-decode")
            profile_before = llm.collective_rpc("glm_hif4_coverage")
            try:
                for _ in range(profile_steps):
                    results = engine.step()
                    if len(results) != batch or any(result.finished for result in results):
                        raise RuntimeError("The decode cohort changed during profiling")
            finally:
                llm.stop_profile()
            traced = llm.collective_rpc("glm_hif4_coverage")
            replays = [new.get(key, 0) - old.get(key, 0) for old, new in zip(profile_before, traced, strict=True)]
            write_json(
                report_path.with_suffix(".trace.json"),
                {
                    "steps": profile_steps,
                    "replays": replays,
                    "paths": sorted(
                        str(path.relative_to(profile_dir)) for path in set(profile_dir.iterdir()) - existing
                    ),
                },
            )
    finally:
        engine.abort_request(list(requests))
    replays = [new.get(key, 0) - old.get(key, 0) for old, new in zip(before, after, strict=True)]
    if len(replays) != 4 or any(n < measured_steps - 1 for n in replays) or len(set(replays)) != 1:
        raise RuntimeError(f"Decode benchmark lacks full-batch ACL replay: steps={measured_steps}, replays={replays}")
    elapsed = end - start
    decode = measured_steps * batch / elapsed
    report = {
        "mode": "FULL_DECODE_ONLY",
        "batch": batch,
        "max_batched_tokens": max_batched_tokens,
        "kv_cache_gib_per_rank": kv_cache_gib,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "steps": measured_steps,
        "output_tokens": measured_steps * batch,
        "seconds": elapsed,
        "prefill_and_warmup_seconds": start - prefill_start,
        "decode_tok_s": decode,
        "target_tok_s": DECODE_TARGET_TOK_S,
        "target_met": decode >= DECODE_TARGET_TOK_S,
        "replays": replays,
        "prompt_lengths": [len(x["prompt_token_ids"]) for x in cohort],
        "min_generated_tokens": min(generated.values()),
        "max_generated_tokens": max(generated.values()),
    }
    if token_hashes:
        report["token_prefix_sha256"] = [digest.hexdigest() for digest in token_hashes.values()]
    write_json(report_path, report)
    print("FULL_DECODE_ONLY benchmark " + json.dumps(report), flush=True)
    return report


def read_predictions(path, rows):
    if not path.exists():
        return {}
    expected = {row["source_id"]: row for row in rows}
    seen = {}
    with path.open("r+", encoding="utf-8") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith("\n"):
                stream.seek(offset)
                stream.truncate()
                break
            item = json.loads(line)
            key = item["source_id"]
            if key not in expected:
                raise ValueError(f"Unexpected question {key} in {path}")
            original = expected[key]
            if (item["sample_id"], item["domain"], item["gold"]) != (
                original["sample_id"],
                original["domain"],
                original["answer"],
            ):
                raise ValueError(f"Saved question {key} differs from the dataset")
            if item.get("finish_reason") == "abort":
                continue
            if key in seen:
                raise ValueError(f"Repeated completed question {key} in {path}")
            seen[key] = item
    return seen


def evaluate_dataset(llm, dataset, rows, prompts, protocol, results_dir):
    title = protocol["dataset"]
    limit = protocol["limit"]
    results_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = results_dir / "protocol.json"
    if protocol_path.is_file() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise RuntimeError(f"Existing predictions in {results_dir} use a different evaluation protocol")
    write_json(protocol_path, protocol)
    predictions = results_dir / "predictions.jsonl"
    seen = read_predictions(predictions, rows[:limit])
    pending = [(index, row, prompts[index]) for index, row in enumerate(rows[:limit]) if row["source_id"] not in seen]
    if pending:
        before = llm.collective_rpc("glm_hif4_coverage")
        if protocol["graph_mode"] == "ACL PIECEWISE":
            before = verify_graph(llm, prompts, before, results_dir)
        write_json(results_dir / "runtime-before.json", before)
        print(f"Starting {title} evaluation. Resuming from {len(seen)}/{limit}.", flush=True)
        engine = llm.llm_engine
        requests = {}
        specs = {row["source_id"]: (index, row, prompt) for index, row, prompt in pending}

        def enqueue(source_id, attempt):
            index, row, prompt = specs[source_id]
            request_id = f"{dataset}-{source_id}" if attempt == 0 else f"{dataset}-{source_id}-retry-{attempt}"
            sampling = SamplingParams(
                temperature=protocol["temperature"],
                top_p=protocol["top_p"],
                seed=protocol["seed"] + index,
                max_tokens=protocol["max_output_tokens"],
                skip_special_tokens=False,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            engine.add_request(request_id, tokens_input(prompt["prompt_token_ids"]), sampling)
            requests[request_id] = row, prompt

        for source_id in specs:
            enqueue(source_id, 0)
        clock = time.monotonic()
        next_runtime_sample = clock + 30
        prompt_tokens, output_tokens = 0, 0
        initially_completed = len(seen)
        retried = set()
        with predictions.open("a", encoding="utf-8", buffering=1) as stream:
            while engine.has_unfinished_requests():
                aborted = []
                for row, result in step_finished(engine, requests):
                    (output,) = result.outputs
                    if output.finish_reason == "abort":
                        aborted.append(row["source_id"])
                        continue
                    answer, has_reasoning = extract_answer(output.text, dataset)
                    record = {
                        "source_id": row["source_id"],
                        "sample_id": row["sample_id"],
                        "domain": row["domain"],
                        "gold": row["answer"],
                        "prediction": answer,
                        "text": output.text,
                        "has_reasoning": has_reasoning,
                        "finish_reason": output.finish_reason,
                        "stop_reason": output.stop_reason,
                        "output_tokens": len(output.token_ids),
                        "prompt_tokens": len(result.prompt_token_ids),
                        "preemptions": getattr(result.metrics, "num_preemptions", 0),
                        "correct": answer == row["answer"],
                    }
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    seen[row["source_id"]] = record
                    duration = time.monotonic() - clock
                    prompt_tokens += record["prompt_tokens"]
                    output_tokens += record["output_tokens"]
                    completed = len(seen) - initially_completed
                    print(
                        f"{title} {len(seen)}/{limit}, cumulative seconds {duration:.1f}, "
                        f"questions/s {completed / duration:.3f}, "
                        f"prefill tok/s {prompt_tokens / duration:.2f}, "
                        f"output tok/s {output_tokens / duration:.2f}",
                        flush=True,
                    )
                for source_id in aborted:
                    if source_id in retried:
                        raise RuntimeError(f"{title} question {source_id} aborted twice. Resume from {results_dir}.")
                    retried.add(source_id)
                    print(f"{title} retrying aborted question {source_id} with its original request seed.", flush=True)
                    enqueue(source_id, 1)
                if time.monotonic() >= next_runtime_sample:
                    write_json(results_dir / "runtime-live.json", llm.collective_rpc("glm_hif4_coverage"))
                    next_runtime_sample = time.monotonic() + 60
        if requests:
            raise RuntimeError(f"{len(requests)} {title} requests did not return results")
        write_json(results_dir / "runtime-after.json", llm.collective_rpc("glm_hif4_coverage"))
    correct = sum(row["correct"] for row in seen.values())
    domains = {}
    for domain in sorted({row["domain"] for row in seen.values()}):
        counts = Counter(row["correct"] for row in seen.values() if row["domain"] == domain)
        domains[domain] = {"correct": counts[True], "total": sum(counts.values())}
    summary = {
        "complete": len(seen) == len(rows),
        "correct": correct,
        "total": len(seen),
        "accuracy": correct / len(seen) if seen else None,
        "domains": domains,
        "with_reasoning": sum(row["has_reasoning"] for row in seen.values()),
        "unparsed": sum(row["prediction"] is None for row in seen.values()),
        "hit_output_limit": sum(row["finish_reason"] == "length" for row in seen.values()),
        "prompt_tokens": sum(row["prompt_tokens"] for row in seen.values()),
        "output_tokens": sum(row["output_tokens"] for row in seen.values()),
        "max_output_tokens_observed": max((row["output_tokens"] for row in seen.values()), default=0),
        "preemptions": sum(row["preemptions"] for row in seen.values()),
    }
    write_json(results_dir / "summary.json", summary)
    print(f"{title} summary " + json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", default=MODEL, help="ModelSlim HiF4 export directory")
    cli.add_argument("--dataset", choices=(*DATASETS, "both"), default="gpqa")
    cli.add_argument("--results-dir", type=Path, default=RESULTS / "offline-mxfp8")
    cli.add_argument("--batch", type=int, default=24)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--max-model-len", type=int)
    cli.add_argument("--max-output-tokens", type=int, default=8192)
    cli.add_argument("--temperature", type=float, default=0)
    cli.add_argument("--top-p", type=float, default=1)
    cli.add_argument("--seed", type=int, default=0)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--graph", action="store_true")
    modes.add_argument("--benchmark-full-decode", action="store_true")
    modes.add_argument("--full-decode", action="store_true")
    cli.add_argument("--decode-benchmark-tokens", type=int, default=32, help="Measured full-batch decode iterations")
    cli.add_argument("--max-batched-tokens", type=int)
    cli.add_argument("--kv-cache-gib", type=int, help="Per-rank KV cache budget for FULL_DECODE_ONLY")
    cli.add_argument("--long-context-probe", type=int, help="Input token count for a 16-token graph replay probe")
    cli.add_argument(
        "--profile-decode-sweep",
        action="store_true",
        help="Profile stable decode at batches 1, 8, 32, 128 and the configured batch",
    )
    cli.add_argument("--decode-benchmark-sweep", action="store_true", help="Time a decode sweep without the profiler")
    cli.add_argument(
        "--decode-benchmark-hash-tokens",
        action="store_true",
        help="Hash each benchmark request's generated token prefix for paired testing",
    )
    args = cli.parse_args()
    artifacts = resolve_package(args.model, require_artifacts=True)
    apply_package_environment(artifacts)
    full_decode = args.full_decode or args.benchmark_full_decode
    max_batched_tokens = args.max_batched_tokens
    if max_batched_tokens is None:
        max_batched_tokens = 1024 if full_decode else 256
    kv_cache_gib = args.kv_cache_gib if args.kv_cache_gib is not None else (28 if full_decode else 12)
    if args.kv_cache_gib is not None and (not full_decode or kv_cache_gib <= 0):
        cli.error("--kv-cache-gib must be positive and requires FULL_DECODE_ONLY")
    if not 1 <= args.batch <= 198 or max_batched_tokens < args.batch:
        cli.error("batch must be 1–198 and max-batched-tokens must accommodate it")
    if not 0 <= args.seed <= (1 << 63) - 199:
        cli.error("seed must allow an offset for every question")
    if full_decode and (
        args.decode_benchmark_tokens < 16
        or args.max_output_tokens <= args.decode_benchmark_tokens + DECODE_WARMUP_STEPS
    ):
        cli.error("full decode requires at least 16 measured steps and enough output tokens for warmup")
    final_profile = use_final_profile()
    if args.long_context_probe is not None and (not full_decode or args.long_context_probe <= 0):
        cli.error("--long-context-probe must be positive and requires FULL_DECODE_ONLY")
    decode_sweep = args.profile_decode_sweep or args.decode_benchmark_sweep
    if decode_sweep and (not args.benchmark_full_decode or args.batch < 128):
        cli.error("Decode sweeps require --benchmark-full-decode and a batch of at least 128")
    datasets = tuple(DATASETS) if args.dataset == "both" else (args.dataset,)
    if args.limit is not None and any(not 1 <= args.limit <= DATASETS[key][3] for key in datasets):
        cli.error("limit must fit the selected datasets")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    data = {key: read_dataset(key) for key in datasets}
    prompts = {key: [make_prompt(row, tokenizer, thinking=True) for row in rows] for key, rows in data.items()}
    prompt_max = {key: max(len(prompt["prompt_token_ids"]) for prompt in items) for key, items in prompts.items()}
    required_context = max(prompt_max.values()) + args.max_output_tokens
    max_model_len = args.max_model_len if args.max_model_len is not None else required_context
    if args.max_output_tokens <= 0 or max_model_len < required_context:
        cli.error(f"the longest prompt plus the requested output requires {required_context} context tokens")
    if args.long_context_probe is not None:
        extension = args.decode_benchmark_tokens + DECODE_WARMUP_STEPS + 8 if decode_sweep else 16
        if args.long_context_probe + extension > max_model_len:
            cli.error("The long-context probe and its decode steps must fit max_model_len")

    capture_sizes = sorted(
        {args.batch, *(size for size in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160) if size < args.batch)}
    )
    results_root = args.results_dir.resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    graph_mode = "FULL_DECODE_ONLY" if full_decode else "ACL PIECEWISE" if args.graph else "eager"
    manifest_path = artifacts.mxfp8 / "manifest.json"
    if artifacts.ascendv1 is not None:
        manifest_path = artifacts.ascendv1 / "quant_model_description.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    common = {
        "chat_template": "GLM native",
        "thinking": True,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "request_seed": "seed + zero-based question index",
        "samples_per_question": 1,
        "max_output_tokens": args.max_output_tokens,
        "max_model_len": max_model_len,
        "zero_shot": True,
        "tensor_parallel_size": 4,
        "graph_mode": graph_mode,
        "kda_runtime": "native",
        "batch": args.batch,
        "max_batched_tokens": max_batched_tokens,
        "mxfp8_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }
    common["source_index_sha256"] = artifacts.source_hash or manifest["source_index_sha256"]
    if full_decode:
        common.update(kv_cache_gib_per_rank=kv_cache_gib, decode_target_tok_s=DECODE_TARGET_TOK_S)
        expert_layout = os.environ.get("GLM_HIF4_EXPERT_UNPACK_NK")
        if expert_layout in ("1", "simt"):
            common["expert_decode_layout"] = "simt_nk_gmm" if expert_layout == "simt" else "nk_transposed_gmm"
        if os.environ.get("GLM_HIF4_FUSED_A4") == "1":
            common["a4_decode_qdq"] = "fused_triton"
        if os.environ.get("GLM_HIF4_FUSED_A8") == "1":
            common["a8_decode_qdq"] = "fused_reference_lut"
    if final_profile:
        factors = artifacts.factors
        if os.environ.get("GLM_HIF4_NATIVE_DSA_FP4") != "compact" or factors is None:
            cli.error("The final validation requires compact FP4 and both HiGPTQ artifacts")
        expert_manifest_name = "higptq-replay-audit.json" if artifacts.ascendv1 is not None else "manifest.json"
        expert_manifest = (artifacts.experts / expert_manifest_name).read_bytes()
        common.update(
            dsa_cache="FP4 E2M1 group16 BF16 scale",
            lightning_indexer="HiF4 A4C4 QDQ with HiGPTQ C4 and BF16 cache",
            expert_manifest_sha256=hashlib.sha256(expert_manifest).hexdigest(),
            indexer_factors_sha256=hashlib.sha256(factors.read_bytes()).hexdigest(),
        )
    plan = {
        "results_dir": str(results_root.relative_to(WORK)) if results_root.is_relative_to(WORK) else str(results_root),
        "datasets": [
            {
                "key": key,
                "title": DATASETS[key][0],
                "total": args.limit or DATASETS[key][3],
                "max_prompt_tokens": prompt_max[key],
            }
            for key in datasets
        ],
        "benchmark_only": args.benchmark_full_decode,
        **common,
    }
    write_json(results_root / "run-plan.json", plan)
    print("GLM evaluation plan " + json.dumps(plan), flush=True)
    profile_dir = None
    if full_decode or args.graph:
        if args.profile_decode_sweep:
            benchmark_sizes = sorted({1, 8, 32, 128, args.batch})
        elif args.decode_benchmark_sweep:
            benchmark_sizes = capture_sizes
        else:
            benchmark_sizes = [args.batch]
        sizes = capture_sizes
        if args.benchmark_full_decode and (decode_sweep or not args.long_context_probe):
            sizes = benchmark_sizes
        options = engine_options(sizes, full_decode=full_decode)
        if args.profile_decode_sweep:
            profile_dir = results_root / "traces"
            profile_dir.mkdir(exist_ok=True)
            options["profiler_config"] = {
                "profiler": "torch",
                "torch_profiler_dir": str(profile_dir),
                "torch_profiler_with_stack": False,
                "ignore_frontend": True,
            }
    else:
        options = {"enforce_eager": True}
    llm = LLM(
        model=args.model,
        served_model_name="glm53-flash-hif4",
        dtype="bfloat16",
        language_model_only=True,
        tensor_parallel_size=4,
        seed=args.seed,
        distributed_executor_backend="mp",
        load_format="glm_hif4_tp4",
        enable_prefix_caching=False,
        max_model_len=max_model_len,
        max_num_seqs=args.batch,
        max_num_batched_tokens=max_batched_tokens,
        kv_cache_memory_bytes=(kv_cache_gib if full_decode else 12) * 1024**3 if full_decode or args.graph else None,
        gpu_memory_utilization=0.87,
        disable_log_stats=False,
        **options,
    )
    if llm.llm_engine.model_config.max_model_len != max_model_len:
        raise RuntimeError("The engine did not use the requested context length")
    ranks = llm.collective_rpc("glm_hif4_coverage")
    if artifacts.ascendv1 is not None:
        expected_matrices = sum(name.endswith(".weight") and tag == "W8A8_MXFP8" for name, tag in manifest.items())
    else:
        layers = native_kda_layers(llm.llm_engine.model_config.hf_text_config.layer_types)
        expected_matrices = manifest["matrix_count"] - sum(
            is_native_kda(name, layers) for name in manifest["weight_map"]
        )
    if len(ranks) != 4 or any(rank.get("mxfp8_offline_weight_matrices") != expected_matrices for rank in ranks):
        raise RuntimeError("The four ranks did not load all offline MXFP8 matrices")
    if final_profile and any(rank.get("higptq_expert_matrices") != 42 * 288 * 3 for rank in ranks):
        raise RuntimeError("The four ranks did not load all HiGPTQ expert matrices")
    write_json(results_root / "runtime-initial.json", ranks)
    if full_decode:
        cohort = prompts.get("gpqa")
        if cohort is None:
            cohort = [make_prompt(row, tokenizer, thinking=True) for row in read_dataset("gpqa")]
        if args.long_context_probe and not decode_sweep:
            pattern = cohort[0]["prompt_token_ids"]
            length = args.long_context_probe
            ids = (pattern * ((length + len(pattern) - 1) // len(pattern)))[:length]
            before = llm.collective_rpc("glm_hif4_coverage")
            start = time.monotonic()
            (result,) = llm.generate(
                [{"prompt_token_ids": ids}],
                SamplingParams(temperature=0, max_tokens=16, ignore_eos=True),
                use_tqdm=False,
            )
            after = llm.collective_rpc("glm_hif4_coverage")
            replays = [
                last.get("acl_replays", 0) - first.get("acl_replays", 0)
                for first, last in zip(before, after, strict=True)
            ]
            if len(result.prompt_token_ids) != length or len(result.outputs[0].token_ids) != 16 or min(replays) < 14:
                raise RuntimeError(f"Incomplete {length}-token context probe: {replays=}")
            report = {
                "input_tokens": length,
                "output_tokens": 16,
                "acl_replays": replays,
                "seconds": time.monotonic() - start,
            }
            write_json(results_root / "long-context-verify.json", report)
            print("GLM long context probe " + json.dumps(report), flush=True)
        if decode_sweep:
            for size in benchmark_sizes:
                benchmark_full_decode(
                    llm,
                    cohort,
                    size,
                    args.decode_benchmark_tokens,
                    args.max_output_tokens,
                    max_batched_tokens,
                    kv_cache_gib,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=args.seed,
                    report_path=results_root / f"decode-batch-{size}.json",
                    profile_dir=profile_dir,
                )
            pattern = cohort[0]["prompt_token_ids"]
            length = args.long_context_probe or 32768
            long_prompt = {"prompt_token_ids": (pattern * ((length + len(pattern) - 1) // len(pattern)))[:length]}
            benchmark_full_decode(
                llm,
                [long_prompt],
                1,
                args.decode_benchmark_tokens,
                args.max_output_tokens,
                max_batched_tokens,
                kv_cache_gib,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                report_path=results_root / f"decode-long-{length}.json",
                profile_dir=profile_dir,
            )
            return
        benchmark = benchmark_full_decode(
            llm,
            cohort,
            args.batch,
            args.decode_benchmark_tokens,
            args.max_output_tokens,
            max_batched_tokens,
            kv_cache_gib,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            report_path=results_root / "graph-verify.json",
            hash_tokens=args.decode_benchmark_hash_tokens,
        )
        if final_profile:
            ranks = llm.collective_rpc("glm_hif4_coverage")
            for rank in ranks:
                expected = (
                    "indexer_higptq_pool_rows",
                    "indexer_higptq_tail_rows",
                    "native_kda_projection_calls",
                    "indexer_a4_queries",
                    "dsa_native_fp4_attention_calls",
                )
                if rank.get("dsa_native_fp4_physical_bytes_per_token") != 320 or any(not rank.get(k) for k in expected):
                    raise RuntimeError(f"Final-profile runtime coverage is incomplete: {rank}")
            write_json(results_root / "final-profile-coverage.json", ranks)
        if args.benchmark_full_decode:
            return
        if not benchmark["target_met"]:
            raise RuntimeError(
                f"Decode throughput {benchmark['decode_tok_s']:.2f} tok/s is below {DECODE_TARGET_TOK_S:g} tok/s"
            )
    for key in datasets:
        title, _, digest, count = DATASETS[key]
        protocol = {
            "dataset": title,
            "count": count,
            "limit": args.limit or count,
            "sha256": digest,
            "max_prompt_tokens": prompt_max[key],
            **common,
        }
        if key == "gpqa":
            protocol["answer_extraction"] = "last Answer: X after </think>"
        else:
            protocol.update(
                answer_extraction=r"last \boxed{integer} after </think>",
                dataset_revision=AIME_REVISION,
                dataset_source="MathArena/aime_2026",
            )
        evaluate_dataset(llm, key, data[key], prompts[key], protocol, results_root / key)


if __name__ == "__main__":
    main()
