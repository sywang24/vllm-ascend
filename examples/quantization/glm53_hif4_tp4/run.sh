#!/usr/bin/env bash
set -euo pipefail

: "${WORK:?Set WORK to an absolute experiment directory}"
: "${VLLM:?Set VLLM to the vLLM source checkout}"
: "${VLLM_ASCEND:?Set VLLM_ASCEND to the vLLM-Ascend source checkout}"
: "${MODELSLIM:?Set MODELSLIM to the companion ModelSlim checkout}"
: "${GLM_HIF4_MODEL:?Set GLM_HIF4_MODEL to the ModelSlim HiF4 export directory}"

ascend_example=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$ascend_example:$VLLM:$VLLM_ASCEND:$MODELSLIM${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONUTF8=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TORCH_EXTENSIONS_DIR="$WORK/runtime/torch-extensions-cann93"
export TRITON_CACHE_DIR="$WORK/runtime/triton-cache-cann93"
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export HCCL_SOCKET_IFNAME=lo HCCL_IF_IP=127.0.0.1
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-CCU_SCHED}"
export GLM_HIF4_MODEL GLM_HIF4_WORK_DIR="$WORK"

mkdir -p "$WORK"
cd "$WORK"
case "${1:-}" in
  --validate-runtime)
    shift
    module=smoke
    ;;
  --validate-integration)
    shift
    export GLM_HIF4_DIAGNOSTIC=1
    module=integration
    ;;
  --validate-dsa-fp4)
    shift
    module=dsa_fp4_pilot
    ;;
  --benchmark-ops)
    shift
    module=benchmark_ops
    ;;
  --capture-calibration)
    shift
    module=calibration
    ;;
  *)
    module=evaluate
    ;;
esac
exec python3 -m "$module" "$@"
