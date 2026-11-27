# SPDX-License-Identifier: Apache-2.0
"""Validate ModelSlim tags and exercise both prefill and cached decode on A5."""

import argparse
import json
from collections import Counter
from pathlib import Path

from safetensors import safe_open
from vllm import LLM, SamplingParams


def verify_recipe(checkpoint):
    tags = json.loads((checkpoint / "quant_model_description.json").read_text())
    cfg = json.loads((checkpoint / "config.json").read_text())["text_config"]
    expected = set()
    for i, kind in enumerate(cfg["layer_types"]):
        names = ["expert_gate_up", "expert_down", "shared_gate_up_proj", "shared_down_proj"]
        if kind == "full_attention":
            names += ["qkv_proj", "o_proj", "gqa_prefill", "gqa_history"]
        else:
            names += ["in_proj_qkvz", "in_proj_ba", "out_proj"]
        expected.update(f"{i}.{name}" for name in names)
    # Inspect the on-disk payload and scale headers for every shared expert,
    # including models whose payload and scale fall in different shards.
    headers = {}
    for shard in checkpoint.glob("quant_model_weights*.safetensors"):
        with safe_open(shard, framework="pt") as reader:
            for key in reader.keys():  # noqa: SIM118
                if ".mlp.shared_expert." in key:
                    t = reader.get_slice(key)
                    headers[key] = (t.get_dtype(), t.get_shape())
    for i in range(len(cfg["layer_types"])):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            name = f"model.language_model.layers.{i}.mlp.shared_expert.{proj}"
            dtype, (rows, cols) = headers[name + ".weight"]
            assert tags[name + ".weight"] == "W8A8_MXFP8" and dtype == "F8_E4M3"
            assert headers[name + ".weight_scale"] == ("U8", [rows, cols // 32])
    print("Projection counts:", dict(Counter(tag for key, tag in tags.items() if key.endswith(".weight"))), flush=True)
    return expected


def score_ceval(llm, dataset, answers):
    tokenizer = llm.get_tokenizer()
    labels = "ABCD"
    label_ids = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
    if any(len(ids) != 1 for ids in label_ids):
        raise ValueError("Expected one token per answer label")
    params = SamplingParams(temperature=0, max_tokens=1, allowed_token_ids=[ids[0] for ids in label_ids])
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    correct = 0
    with answers.open("w") as stream:
        for start in range(0, len(rows), 48):
            batch = rows[start : start + 48]
            prompts = []
            for row in batch:
                options = [f"{label}. {text}" for label, text in zip(labels, row["choices"]["text"])]
                content = "\n".join(
                    [
                        row["question"],
                        *options,
                        row.get("instruction", "Respond with just the letter of the correct option."),
                    ]
                )
                prompts.append(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": content}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            for row, output in zip(batch, llm.generate(prompts, params, use_tqdm=False), strict=True):
                answer = output.outputs[0].text.strip()
                gold = labels[row["choices"]["label"].index(row["answerKey"])]
                correct += answer == gold
                print(json.dumps({"id": row["id"], "answer": answer, "gold": gold}), file=stream)
            stream.flush()
            print(f"C-Eval {start + len(batch)}/{len(rows)}: {correct} correct", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--bf16", action="store_true", help="Run the unquantized source model as a paired baseline")
    parser.add_argument("--ceval", type=Path, help="Optional C-Eval JSONL with id, question, choices and answerKey")
    parser.add_argument("--answers", type=Path, help="Write one result per C-Eval question")
    args = parser.parse_args()
    if bool(args.ceval) != bool(args.answers):
        parser.error("use --ceval and --answers together")
    expected = set() if args.bf16 else verify_recipe(args.checkpoint)
    options = (
        {}
        if args.bf16
        else {
            "load_format": "ascend_hifp4_bf16",
            "worker_extension_cls": "vllm_ascend.model_loader.hifp4.runtime.CoverageWorker",
        }
    )
    llm = LLM(
        model=str(args.checkpoint.resolve()),
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=True,
        language_model_only=True,
        enable_prefix_caching=False,
        max_model_len=4096,
        block_size=512,
        max_num_batched_tokens=1024,
        max_num_seqs=12,
        gpu_memory_utilization=0.86,
        seed=0,
        **options,
    )
    before = llm.collective_rpc("hifp4_coverage")[0] if expected else {}
    prompts = ["The days of the week are Monday, Tuesday,", "中国的首都是"]
    outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=8, ignore_eos=True))
    after = llm.collective_rpc("hifp4_coverage")[0] if expected else {}
    missing = sorted(k for k in expected if after.get(k, 0) <= before.get(k, 0))
    if missing:
        raise RuntimeError(f"Quantization paths not exercised during generation: {missing}")
    for output in outputs:
        assert len(output.outputs[0].token_ids) == 8
        print(output.prompt, repr(output.outputs[0].text))
    if expected:
        print(f"Verified {len(expected)} per-layer execution counters.", flush=True)
    if args.ceval:
        score_ceval(llm, args.ceval, args.answers)


if __name__ == "__main__":
    main()
