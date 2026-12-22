# GLM-5.3-Flash HiF4 validation on four Ascend NPUs

The registered vLLM loader `glm_hif4_tp4` selects the GLM worker automatically.
Its implementation lives under `vllm_ascend/model_loader/glm_hif4`.

| Component | Calibrated profile |
| --- | --- |
| Routed experts | HiF4 W4A4. Offline HiGPTQ W4 codes and scales stay packed in HBM. Runtime applies A4 QDQ and unpacks the selected expert weights. |
| Shared experts and supported other linears | Offline MXFP8 W8 codes and scales, decoded once to BF16 at load. Runtime MXFP8 A8 QDQ. |
| KDA linear attention | Native BF16. |
| Lightning Indexer | HiF4 A4C4. The cache write applies C4 HiGPTQ QDQ and stores BF16 values for direct reads. |
| DSA | BF16 query and compact A5 FP4 E2M1 storage, with 16 values per group and BF16 scales. Attention calls `mixed_quant_sparse_flash_mla`. |

## Prepare the runtime

Use the same CANN 9.3 image as the validation with four allocated A5 NPUs and
the host driver mounted.

```text
quay.io/ascend/vllm-ascend@sha256:e82cd21135208096f6e19f7842659a65c4e8ecbba6d7c38c38aa0a0e7556f7ec
```

Use vLLM `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` and this vLLM-Ascend
branch based on Qwen validation commit `a5f0ebeeebf5a30a6ab8f3a2ec419741f5e5ae98`.
Inside the image, set `VLLM`, `VLLM_ASCEND` and `MODELSLIM` to the
corresponding source checkouts and `WORK` to a writable experiment directory.
The image provides the A5 FP4 operator bindings.

```bash
export VLLM VLLM_ASCEND MODELSLIM WORK
export ASCEND_EXAMPLE="$VLLM_ASCEND/examples/quantization/glm53_hif4_tp4"
bash "$ASCEND_EXAMPLE/prepare-runtime.sh"
export PYTHONPATH="$VLLM:$VLLM_ASCEND:$MODELSLIM${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
```

## Serve a HiF4 Sweep export

Use this path for an uncalibrated multimodal checkpoint. The Sweep run used
the vLLM revision above with Ascend extensions built from
`da6293eff49053d4b50f6dc46f8b3a81eda1e518`. Set `SOURCE` to the original BF16
model and `SWEEP` to the msModelSlim AscendV1 export. The loader detects
`sweep-audit.json` and checks the tensor inventory against the source model.
Keep `quant_model_description.json`, `quant_model_weights.safetensors.index.json`
and the weight shards together in the export directory.

- Routed experts use packed HiF4 W4 weights in groups of 64. The worker
  unpacks active weights and quantizes and dequantizes A4 inputs for BF16 GMM.
- Shared experts and other selected text and vision projections use MXFP8
  W8A8 in groups of 32. KDA, router gates and the LM head retain native precision.
- Lightning Indexer applies HiF4 A4C4 quantization and dequantization.
  It stores completed pooled keys in BF16. DSA uses BF16 queries with compact
  FP4 KV storage and `mixed_quant_sparse_flash_mla`.

Set `HCCL_SOCKET_IFNAME` to the interface on the host if needed. The command
below keeps the vision encoder enabled. The context limit includes the prompt,
image tokens and generated tokens. Set the output budget in each client request.

```bash
export GLM_HIF4_SOURCE_MODEL="$SOURCE" GLM_HIF4_MODEL="$SWEEP"
export GLM_HIF4_WORK_DIR="$WORK" VLLM_USE_BREAKABLE_CUDAGRAPH=0
export GLM_HIF4_FUSED_A4=1 GLM_HIF4_FUSED_A8=1 GLM_HIF4_FAST_PREFILL=1
export GLM_HIF4_EXPERT_UNPACK_NK=planes GLM_HIF4_PLANES_2K=1
export GLM_HIF4_PREFILL_GMM=1 GLM_HIF4_A4_BEFORE_DISPATCH=1 GLM_HIF4_FULL_DECODE=1
export HCCL_USE_NET_LAYER=0 HCCL_OP_EXPANSION_MODE=CCU_SCHED
vllm serve "$SWEEP" --host 127.0.0.1 --port 18264 --served-model-name glm53-hif4 \
  --load-format glm_hif4_tp4 --dtype bfloat16 \
  --tensor-parallel-size 4 --distributed-executor-backend mp \
  --generation-config vllm --no-enable-prefix-caching --max-model-len 331776 \
  --max-num-seqs 192 --max-num-batched-tokens 2048 --kv-cache-memory-bytes 21474836480 \
  --limit-mm-per-prompt '{"image":7,"video":0}' \
  --additional-config '{"enable_fused_mc2":false,"ascend_compilation_config":{"enable_npugraph_ex":false}}' \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32,64,128,192]}'
```

## Capture calibration and export weights for HiGPTQ

Generate the DirectCast package with the
[GLM ModelSlim recipe](https://gitcode.com/wsy24/msmodelslim/tree/glm53-flash-hif4-export/example/GLM-5.3-Flash).
Place the calibration JSONL under `$WORK/data`, then capture the routed
operands and C4 factors. Run the supplemental pass if the first pass reports
missing groups.

```bash
export GLM_HIF4_MODEL="$WORK/direct-cast"
bash "$ASCEND_EXAMPLE/run.sh" --capture-calibration --output "$WORK/calibration"
bash "$ASCEND_EXAMPLE/run.sh" --capture-calibration --output "$WORK/calibration" \
  --resume-experts --supplement "$MODELSLIM/lab_calib/long_calib.jsonl" \
  "$MODELSLIM/lab_calib/cn_en.jsonl" "$MODELSLIM/lab_calib/laos_calib.jsonl"
```

Run the ModelSlim v1 HiGPTQ recipe and its audit script using that capture.
Point the loader to the AscendV1 export and set `GLM_HIF4_SOURCE_MODEL` to the
original checkpoint directory inside the container. Keep `indexer-factors.pt`
beside `higptq-replay-audit.json` in the export directory.

## Start vLLM with HiGPTQ

```bash
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export GLM_HIF4_SOURCE_MODEL="$SOURCE"
vllm serve "$WORK/higptq" --load-format glm_hif4_tp4 --dtype bfloat16 \
  --language-model-only --tensor-parallel-size 4 --distributed-executor-backend mp \
  --no-enable-prefix-caching --max-model-len 168960 \
  --max-num-seqs 192 --max-num-batched-tokens 2048 --kv-cache-memory-bytes 30064771072 \
  --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false}}' \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32,64,128,192]}'
```

## Evaluate GPQA Diamond and AIME 2026

Place the exact validation files under `$WORK/data`.

| File | Coverage | SHA-256 |
| --- | --- | --- |
| `gpqa_diamond.jsonl` | 198 test questions | `4b4fc747aecebaf3d90199815c1222a158a1421553b0631349302e222e65bd61` |
| `aime2026.matharena-10b4e45.jsonl` | 30 AIME I/II questions, MathArena revision `10b4e45b7a503075d4da8a0d57916a4f06ce6bd2` | `8ba9eed9f2df8ccb5e06395e719dff1f52dc22d3f89983f5092edec51ac5ac5c` |
| `arc-train-ceval-dev-calibration.jsonl` | ARC train and C-Eval dev prompts | `84ce47e63fd0ce49803dd583488a40021e5bfb40ab70404d2ebdfe899dbcecaa` |

Run the offline evaluator on a free group of four NPUs. It starts its own
engine, enables reasoning in the GLM chat template and benchmarks
`FULL_DECODE_ONLY` before scoring. Reuse the same results directory and
settings to resume saved predictions.

```bash
export GLM_HIF4_MODEL="$WORK/higptq"
bash "$ASCEND_EXAMPLE/run.sh" --dataset gpqa --full-decode \
  --max-model-len 168960 --max-output-tokens 163840 --temperature 1 --top-p 0.95 \
  --seed 0 --batch 192 --max-batched-tokens 2048 --kv-cache-gib 28 \
  --long-context-probe 163840 --results-dir "$WORK/results/gpqa"
```

Use `--dataset aime2026` and a distinct results directory for AIME 2026.
The same script supports `--benchmark-full-decode` for performance checks.
`GLM_HIF4_EXPERT_UNPACK_NK=simt`, `GLM_HIF4_FUSED_A4=1` and
`GLM_HIF4_FUSED_A8=1` opt into the corresponding decode experiments.
