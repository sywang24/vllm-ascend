# GLM-5.3-Flash HiF4 Sweep on four Ascend NPUs

Use `--load-format glm_hif4_tp4` for the 45-layer multimodal
`hif4_sweep` export. The loader selects the TP4 worker, keeps the vision
encoder enabled and uses the same execution settings for text and images.

| Component | Weight, activation and cache formats |
| --- | --- |
| Routed experts | Packed HiF4 W4 in groups of 64. Each worker unpacks active experts for BF16 grouped matmul. Both inputs use A4 quantization and dequantization (QDQ). |
| Shared experts, dense MLPs and selected text and vision projections | MXFP8 W8 in groups of 32, decoded to BF16 at load. Dynamic A8 QDQ. |
| KDA linear attention, router gates and LM head | Original precision. |
| Lightning Indexer | HiF4 A4C4 QDQ on queries and completed pooled keys. Cache storage is BF16 with FP32 unfinished pools. |
| DSA | BF16 queries and packed FP4 E2M1 KV records of 320 bytes per token and layer, using `mixed_quant_sparse_flash_mla`. |

## Prepare the model and runtime

Set `SOURCE` to the original GLM checkpoint directory and `SWEEP` to the
msModelSlim AscendV1 export directory. Keep `sweep-audit.json`,
`quant_model_description.json`, `quant_model_weights.safetensors.index.json`
and all weight shards together. The loader verifies the original index,
the export metadata and each tensor's quantization tag.

The validation used four Ascend 950DT NPUs, CANN 9.3.0.P253, vLLM
`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` and the Python sources from
this branch. It reused the image's Ascend extensions built from
`da6293eff49053d4b50f6dc46f8b3a81eda1e518`. In that environment, set
`VLLM_ASCEND` to a writable checkout of this branch. From inside the image,
copy the matching extensions and build metadata into that checkout.

```bash
src=/vllm-workspace/vllm-ascend/vllm_ascend
dst="${VLLM_ASCEND:?Set VLLM_ASCEND to the checkout path}/vllm_ascend"
cp -a "$src/_cann_ops_custom" "$dst/"
cp -p "$src"/*.so "$src/_build_info.py" "$src/_version.py" "$dst/"
export PYTHONPATH="$VLLM_ASCEND:/vllm-workspace/vllm:${PYTHONPATH:-}"
```

## Serve the multimodal model

The worker uses planar expert unpacking with 2,048 lanes, fused activation
QDQ, A4 before unweighted dispatch and device-side prefill GMM. Set
`HCCL_SOCKET_IFNAME` to the host interface if needed. Leave speculative
decoding and prefix caching disabled.

```bash
export GLM_HIF4_SOURCE_MODEL="${SOURCE:?Set SOURCE to the original checkpoint}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_BREAKABLE_CUDAGRAPH=0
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

The context limit of 331,776 tokens includes input text, image tokens and
generated tokens. The evaluation client set `max_tokens` to 163,840 for GPQA
Diamond and 320,000 for MMMU-Pro.
