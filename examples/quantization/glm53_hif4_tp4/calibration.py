# SPDX-License-Identifier: Apache-2.0
"""Capture real routed operands and fit Indexer HiGPTQ for the TP4 profile."""

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from evaluate import DATASETS, MODEL, write_json
from msmodelslim.model.glm_5_next.hif4.artifacts import INDEX
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.distributed import get_tensor_model_parallel_rank

from vllm_ascend.model_loader.glm_hif4.indexer_higptq import IndexerCalibration
from vllm_ascend.model_loader.glm_hif4.package import WORK, apply_package_environment, resolve_package
from vllm_ascend.model_loader.glm_hif4.runtime import GlmHiF4Worker, hif4_qdq, native_kda_layers, use_final_profile


class ExpertCalibration:
    def __init__(self, rank):
        self.rank = rank
        self.split = None
        self.limits = {"calibration": 256, "heldout": 64}
        self.entries = defaultdict(list)
        self.totals = defaultdict(int)
        self.missing = None

    def scan(self, output, layers, split):
        self.missing = set()
        coverage = {}
        for layer in layers:
            projections = ("gate_up", "down") if self.rank == 0 else ("down",)
            path = output / f"{split}-rank{self.rank}-layer{layer:02}.safetensors"
            with safe_open(path, framework="pt", device="cpu") as reader:
                stored = set(reader.keys())
                for projection in projections:
                    counts = []
                    for expert in range(288):
                        name = f"{projection}.{expert}"
                        if name not in stored:
                            self.missing.add((layer, projection, expert))
                        counts.append(reader.get_slice(name).get_shape()[0] if name in stored else 0)
                    coverage[f"{layer}.{projection}"] = {"minimum_rows": min(counts), "missing": counts.count(0)}
        self.missing_layers = {key[0] for key in self.missing}
        return coverage

    def observe(self, inputs, activation, projection):
        if self.split is None or (self.rank != 0 and projection == "gate_up"):
            return
        layer = int(re.search(r"\.layers\.(\d+)\.", inputs.layer.layer_name)[1])
        if self.missing is not None and layer not in self.missing_layers:
            return
        boundaries = inputs.group_list.detach().cpu().tolist()
        if inputs.group_list_type == 1:
            counts = boundaries
        elif inputs.group_list_type == 0:
            counts = [right - left for left, right in zip([0, *boundaries], boundaries)]
        else:
            raise ValueError(f"Unexpected routed group format: {inputs.group_list_type}")
        if len(counts) != 288 or sum(counts) != activation.shape[0] or min(counts) < 0:
            raise ValueError("Calibration operands disagree with MoE dispatch")
        picked = []
        start = 0
        for expert, count in enumerate(counts):
            key = self.split, layer, projection, expert
            take = (
                min(count, self.limits[self.split] - self.totals[key])
                if self.missing is None or key[1:] in self.missing
                else 0
            )
            if take:
                picked.append((key, activation[start : start + take]))
                self.totals[key] += take
            start += count
        if picked:
            packed = torch.cat([part for _, part in picked]).bfloat16().cpu()
            for (key, _), block in zip(picked, packed.split([part.shape[0] for _, part in picked]), strict=True):
                self.entries[key].append(block)

    def save(self, output, layers, split, *, resume=False):
        if resume:
            for layer in self.missing_layers:
                updates = {
                    f"{projection}.{expert}": torch.cat(self.entries.pop((split, layer, projection, expert)))
                    for item, projection, expert in self.missing
                    if item == layer and self.totals[split, layer, projection, expert]
                }
                if not updates:
                    continue
                path = output / f"{split}-rank{self.rank}-layer{layer:02}.safetensors"
                with safe_open(path, framework="pt", device="cpu") as reader:
                    if updates.keys() & set(reader.keys()):
                        raise ValueError("Calibrated expert supplement overlaps an existing operand")
                    combined = {key: reader.get_tensor(key) for key in reader.keys()}  # noqa: SIM118
                    temporary = path.with_suffix(".partial")
                    save_file({**combined, **updates}, temporary)
                    temporary.replace(path)
            return self.scan(output, layers, split)
        coverage = {}
        for layer in layers:
            projections = ("gate_up", "down") if self.rank == 0 else ("down",)
            tensors = {}
            for projection in projections:
                counts = []
                for expert in range(288):
                    key = split, layer, projection, expert
                    counts.append(self.totals[key])
                    parts = self.entries.pop(key, None)
                    if parts:
                        tensors[f"{projection}.{expert}"] = torch.cat(parts).contiguous()
                coverage[f"{layer}.{projection}"] = {"minimum_rows": min(counts), "missing": counts.count(0)}
            path = output / f"{split}-rank{self.rank}-layer{layer:02}.safetensors"
            temporary = path.with_suffix(".partial")
            save_file(tensors, temporary)
            temporary.replace(path)
        return coverage


class CalibrationWorker(GlmHiF4Worker):
    def load_model(self):
        from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolMetadataBuilder

        self.expert_calibration = ExpertCalibration(get_tensor_model_parallel_rank())
        self.indexer_calibration = IndexerCalibration()
        # Calibration pairs own full per-request query and cache rows.
        AscendIndexerKPoolMetadataBuilder._indexer_row_sharding_supported = lambda *args: False
        super().load_model()

    def set_calibration_split(self, split, capture_experts=True, capture_indexer=True):
        self.expert_calibration.split = split if capture_experts else None
        self.indexer_calibration.split = split if capture_indexer else None

    def scan_calibration_split(self, output, split):
        stop = self.vllm_config.model_config.hf_text_config.num_hidden_layers
        return self.expert_calibration.scan(Path(output), range(3, stop), split)

    def save_calibration_split(self, output, split, resume=False):
        stop = self.vllm_config.model_config.hf_text_config.num_hidden_layers
        return self.expert_calibration.save(Path(output), range(3, stop), split, resume=resume)

    def missing_calibration_rows(self):
        return sum(not self.expert_calibration.totals["calibration", *key] for key in self.expert_calibration.missing)

    def save_indexer_factors(self, output):
        if self.expert_calibration.rank != 0:
            return None
        config = self.vllm_config.model_config.hf_text_config
        layers = sorted({layer for layer, _ in self.indexer_calibration.entries})
        expected = sorted(set(range(config.num_hidden_layers)) - native_kda_layers(config.layer_types))
        if layers != expected:
            raise RuntimeError(f"Expected Indexer layers {expected}, captured {layers}")
        factors, metrics = self.indexer_calibration.fit(hif4_qdq, layers)
        target = Path(output) / "indexer-factors.pt"
        temporary = target.with_suffix(".partial")
        torch.save(factors, temporary)
        temporary.replace(target)
        write_json(Path(output) / "indexer-calibration.json", metrics)
        return metrics


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", default=MODEL, help="ModelSlim DirectCast export directory")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--dataset", type=Path, default=WORK / "data" / "arc-train-ceval-dev-calibration.jsonl")
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument(
        "--resume-experts", action="store_true", help="Keep the existing operands and capture missing experts"
    )
    cli.add_argument("--supplement", type=Path, nargs="*", default=[])
    args = cli.parse_args()
    artifacts = resolve_package(args.model, require_artifacts=True)
    if artifacts.stage == "higptq":
        cli.error("Calibration requires the DirectCast export")
    apply_package_environment(artifacts)
    if not use_final_profile():
        raise RuntimeError("Calibration requires GLM_HIF4_FINAL_PROFILE=1")
    args.output.mkdir(parents=True, exist_ok=True)
    data = args.dataset.read_bytes()
    capture_path = args.output / "capture-manifest.json"
    replay_path = args.output / "replay-manifest.json"
    fingerprint = {
        "data_sha256": hashlib.sha256(data).hexdigest(),
        "tp_size": 4,
        "source_index_sha256": hashlib.sha256((artifacts.source / INDEX).read_bytes()).hexdigest(),
    }
    if args.resume_experts:
        manifest = json.loads(capture_path.read_bytes())
        if any(
            manifest.get(key) != value
            for key, value in fingerprint.items()
            if key != "source_index_sha256" or key in manifest
        ):
            raise ValueError("Cannot resume calibration from a different model, dataset, or tensor parallel size")
    else:
        manifest = {**fingerprint, "splits": {}}
    rows = [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate calibration sample IDs")
    random.Random(20261130).shuffle(rows)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    groups = {"heldout": [], "calibration": []}
    seen_prompts = set()
    for row in rows:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["text"]}], tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        if 16 <= len(ids) <= 512 and tuple(ids) not in seen_prompts:
            seen_prompts.add(tuple(ids))
            split = "heldout" if len(seen_prompts) % 5 == 0 else "calibration"
            groups[split].append((row["sample_id"], ids))
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        language_model_only=True,
        tensor_parallel_size=4,
        worker_cls="calibration.CalibrationWorker",
        load_format="glm_hif4_tp4",
        enforce_eager=True,
        enable_prefix_caching=False,
        max_model_len=2176 if args.resume_experts else 1024,
        max_num_seqs=args.batch,
        max_num_batched_tokens=4096,
        kv_cache_memory_bytes=6 * 1024**3,
        gpu_memory_utilization=0.85,
    )
    sampling = SamplingParams(temperature=0, max_tokens=1)
    # An interrupted update must not leave a replay manifest pointing to changed operands.
    replay_path.unlink(missing_ok=True)
    if not args.resume_experts:
        capture_path.unlink(missing_ok=True)
    indexer_factors_exist = (args.output / "indexer-factors.pt").is_file()
    for split, items in groups.items():
        selected = ([] if indexer_factors_exist else items[:128]) if args.resume_experts else items
        llm.collective_rpc("set_calibration_split", args=(split, not args.resume_experts))
        for offset in range(0, len(selected), args.batch):
            batch = selected[offset : offset + args.batch]
            llm.generate([{"prompt_token_ids": ids} for _, ids in batch], sampling, use_tqdm=False)
            print(f"Calibration capture {split} {offset + len(batch)}/{len(selected)}", flush=True)
        llm.collective_rpc("set_calibration_split", args=(None,))
        hook = "scan_calibration_split" if args.resume_experts else "save_calibration_split"
        coverage = llm.collective_rpc(hook, args=(str(args.output), split))
        manifest["splits"].setdefault(split, {}).update(sample_ids=[item[0] for item in items], ranks=coverage)
        missing = sum(record["missing"] for rank in coverage for record in rank.values())
        print(f"Calibration {split} missing expert operands: {missing}", flush=True)
    if not indexer_factors_exist or not args.resume_experts:
        llm.collective_rpc("save_indexer_factors", args=(str(args.output),))
    if args.resume_experts:
        if not indexer_factors_exist:
            manifest["indexer_sample_ids"] = {
                split: [sample for sample, _ in items[:128]] for split, items in groups.items()
            }
        supplements = manifest["splits"]["calibration"].get("supplements", [])
        prohibited = [
            " ".join(re.findall(r"\w+", json.loads(line)["question"].lower()))
            for _, path, _, _ in DATASETS.values()
            for line in path.read_text().split("\n")
            if line.strip()
        ]
        for path in args.supplement:
            raw = path.read_bytes()
            prompts = []
            for index, line in enumerate(raw.decode("utf-8").split("\n")):
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt = row.get("inputs_pretokenized")
                if not isinstance(prompt, str):
                    continue
                normalized = " ".join(re.findall(r"\w+", prompt.lower()))
                if any(question in normalized for question in prohibited):
                    continue
                ids = tokenizer.encode(prompt, add_special_tokens=False)
                prompts.extend(
                    (f"{index}:{offset}", ids[offset : offset + 2048])
                    for offset in range(0, min(len(ids), 4096), 2048)
                    if len(ids) - offset >= 16
                )
            llm.collective_rpc("set_calibration_split", args=("calibration", True, False))
            captured = []
            for offset in range(0, len(prompts), 4):
                if sum(llm.collective_rpc("missing_calibration_rows")) == 0:
                    break
                batch = prompts[offset : offset + 4]
                llm.generate([{"prompt_token_ids": ids} for _, ids in batch], sampling, use_tqdm=False)
                captured.extend(key for key, _ in batch)
                if offset % 32 == 0:
                    missing = sum(llm.collective_rpc("missing_calibration_rows"))
                    print(f"Expert supplement {path.name} {len(captured)}/{len(prompts)} missing={missing}", flush=True)
            llm.collective_rpc("set_calibration_split", args=(None,))
            supplements.append({"file": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "sample_ids": captured})
        coverage = llm.collective_rpc("save_calibration_split", args=(str(args.output), "calibration", True))
        manifest["splits"]["calibration"].update(ranks=coverage, supplements=supplements)
        missing = sum(record["missing"] for rank in coverage for record in rank.values())
        print(f"Calibration supplemental capture remaining operand groups: {missing}", flush=True)
    write_json(capture_path, manifest)
    ranks = manifest["splits"]["calibration"]["ranks"]
    if len(ranks) == 4 and ranks[0] and all(not record["missing"] for rank in ranks for record in rank.values()):
        replay = {}
        for group in ranks[0]:
            layer, projection = group.split(".")
            if projection != "gate_up":
                continue
            for expert in range(288):
                prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}"
                gate_up = [[f"calibration-rank0-layer{int(layer):02}.safetensors", f"gate_up.{expert}"]]
                for name in ("gate", "up"):
                    replay[f"{prefix}.{name}_proj"] = gate_up
                replay[f"{prefix}.down_proj"] = [
                    [f"calibration-rank{rank}-layer{int(layer):02}.safetensors", f"down.{expert}"]
                    for rank in range(len(ranks))
                ]
        if len(replay) != 42 * 288 * 3:
            raise ValueError(f"Expected 36288 routed expert projections, got {len(replay)}")
        write_json(replay_path, replay)


if __name__ == "__main__":
    main()
