#!/usr/bin/env bash
set -euo pipefail

: "${VLLM:?Set VLLM to a writable vLLM source checkout}"
: "${VLLM_ASCEND:?Set VLLM_ASCEND to a writable vLLM-Ascend source checkout}"

python3 -I - "$VLLM" "$VLLM_ASCEND" <<'PY'
from importlib.util import find_spec
from pathlib import Path
import shutil
import sys

for name, checkout in zip(("vllm", "vllm_ascend"), sys.argv[1:], strict=True):
    src = Path(find_spec(name).origin).parent
    dst = Path(checkout) / name
    if not dst.is_dir() or src.resolve() == dst.resolve():
        raise RuntimeError(f"Expected a separate source checkout for {name}, got {dst}")
    if name == "vllm_ascend":
        shutil.copytree(src / "_cann_ops_custom", dst / "_cann_ops_custom", dirs_exist_ok=True)
        for filename in ("_build_info.py", "_version.py"):
            shutil.copy2(src / filename, dst / filename)
    for binary in src.glob("*.so"):
        shutil.copy2(binary, dst / binary.name)
    print(f"Image build artifacts: {src} -> {dst}")
PY

(
  cd "$VLLM"
  SETUPTOOLS_SCM_PRETEND_VERSION=0.34.0 python3 -I -c \
    'from setuptools_scm import get_version; print(get_version(write_to="vllm/_version.py"))'
)
