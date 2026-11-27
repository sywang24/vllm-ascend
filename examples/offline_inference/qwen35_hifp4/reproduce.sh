#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in an Ascend A5 vLLM image: reproduce.sh BF16_MODEL WORKDIR [CEVAL_JSONL]
set -euo pipefail
model=$(realpath "${1:?pass the Qwen3.5-35B-A3B BF16 directory}")
work=$(realpath -m "${2:?pass a work directory}")
example=$(cd "$(dirname "$0")" && pwd)
ascend=$(git -C "$example" rev-parse --show-toplevel)
ms=${MS_SRC:-$work/msmodelslim}
core=${VLLM_SRC:-$work/vllm}
ms_rev=ef8076ca476cb1ced649f5f1bb5939f85fedff7f
core_rev=62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
mkdir -p "$work"

checkout() {
    local target=$1 url=$2 revision=$3
    if [[ ! -d $target/.git ]]; then
        git init -q "$target"
        git -C "$target" fetch --depth 1 "$url" "$revision"
        git -C "$target" checkout -q --detach FETCH_HEAD
    fi
    [[ $(git -C "$target" rev-parse HEAD) == "$revision" ]] || { echo "Expected $revision in $target" >&2; exit 1; }
}
checkout "$ms" https://gitcode.com/PIPIXIU/msmodelslim.git "$ms_rev"
checkout "$core" https://github.com/vllm-project/vllm.git "$core_rev"

# The ModelSlim adapter and vLLM use different Transformers versions.
python3 -m venv --system-site-packages "$work/ms-env" "$work/infer-env"
slim="$work/ms-env/bin"
infer="$work/infer-env/bin"
"$slim/pip" install 'transformers==5.2.0' 'tokenizers==0.22.2' 'huggingface-hub==1.33.0' 'accelerate==1.16.0' 'easydict==1.13'
"$slim/pip" install --no-deps --no-build-isolation -e "$ms"
VLLM_TARGET_DEVICE=empty "$infer/pip" install --no-deps --no-build-isolation -e "$core"
SOC_VERSION=ascend950dt_9582 COMPILE_CUSTOM_KERNELS=0 "$infer/pip" install --no-deps --no-build-isolation -e "$ascend" -e "$ms"

# The Python checkout uses the device libraries supplied by the A5 image.
image_plugin=/vllm-workspace/vllm-ascend/vllm_ascend
for lib in "$image_plugin"/vllm_ascend_C*.so "$image_plugin"/libengram_hixl.so "$image_plugin"/_cann_ops_custom; do
    target="$ascend/vllm_ascend/${lib##*/}"
    [[ ! -e $lib || -e $target ]] || ln -s "$lib" "$target"
done

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
recipe="$ms/lab_practice/qwen3_5_moe/qwen3_5_35b_a3b_hifp4_mxfp8.yaml"
checkpoint="$work/ascendv1"
if [[ ! -f $checkpoint/.modelslim-revision ]]; then
    [[ ! -e $checkpoint ]] || { echo "Choose an empty work directory or check the incomplete export: $checkpoint" >&2; exit 1; }
    PYTHONPATH="$ms:${PYTHONPATH:-}" "$slim/msmodelslim" quant --model_type Qwen3.5-35B-A3B \
        --model_path "$model" --config_path "$recipe" --save_path "$checkpoint" --device cpu --trust_remote_code true
    printf '%s\n' "$ms_rev" > "$checkpoint/.modelslim-revision"
fi
[[ $(cat "$checkpoint/.modelslim-revision") == "$ms_rev" ]]
export PYTHONPATH="$ascend:$core:$ms:${PYTHONPATH:-}"
args=()
if [[ -n ${3:-} ]]; then
    "$infer/python" "$example/verify.py" "$model" --bf16 --ceval "$3" --answers "$work/bf16.jsonl"
    args=(--ceval "$3" --answers "$work/hifp4.jsonl")
fi
"$infer/python" "$example/verify.py" "$checkpoint" "${args[@]}"
