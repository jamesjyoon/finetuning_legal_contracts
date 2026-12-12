#!/usr/bin/env bash
# One-time setup on a fresh Linux GPU machine (RunPod, Lambda, Vast, a cloud VM...).
# Creates two environments: .venv-train (training) and .venv-eval (vLLM inference),
# because vLLM pins its own torch version.
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv -q --python 3.12 .venv-train
uv pip install -q --python .venv-train -r requirements.txt
uv pip install -q --python .venv-train -r requirements-gpu.txt || \
  echo "WARN: a GPU extra failed to build; training still works (slower / no 4-bit). See README."

uv venv -q --python 3.12 .venv-eval
uv pip install -q --python .venv-eval "vllm==0.35.0" "datasets==5.2.0" "peft==0.22.0" pyyaml scikit-learn nltk pandas

# Data sources (CUAD contracts + LegalBench) from GitHub
[ -d cuad ] || git clone --depth 1 https://github.com/TheAtticusProject/cuad cuad
[ -d legalbench ] || git clone --depth 1 https://github.com/HazyResearch/legalbench legalbench
echo "setup done. Next: see README step 2."
