#!/usr/bin/env bash
# Q2 baseline: pure Qwen2.5-7B direct generation on AIME24, no evolution, no RM.
# Reuses the Q1 generation+eval pipeline so accuracy is on the same scale as Q1.

set -euo pipefail
set -x

export HYDRA_FULL_ERROR=1
ulimit -n 65535
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_EXEC="${PYTHON_EXEC:-.venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-/workspace/s/ddn/gemini/gemini-sharedata/space/wqmu4k88unnm/Models/Qwen/Qwen2.5-7B-Instruct}"

OUT_DIR="${OUT_DIR:-outputs/q2/baseline}"
LOG_DIR="${LOG_DIR:-logs/q2/baseline}"
GEN_JSON="${OUT_DIR}/aime24_qwen25_7b_1.json"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

"${PYTHON_EXEC}" evaluation/main_generation.py \
  --model-path "${MODEL_PATH}" \
  --out-dir "${OUT_DIR}" \
  --log-dir "${LOG_DIR}" \
  --num-samples 1 \
  --batch-size 30 \
  --trainer-gpus-per-node 8 \
  --ray-num-cpus 80 \
  --ray-num-gpus 8 \
  --temperature 0.6 \
  --top-k 20 \
  --top-p 0.95 \
  --prompt-length 2048 \
  --response-length 8192 \
  --max-num-batched-tokens 16384 \
  --max-steps 1 \
  --history-length 1 \
  --enable-python-code false \
  --enable-local-rag false \
  --env-worker-cpus 1.0 \
  --stop-ray-after-run true

"${PYTHON_EXEC}" evaluation/main_eval.py \
  --input "${GEN_JSON}" \
  --output-dir "${OUT_DIR}" \
  --k 1 \
  --strict-k true

echo "[Q2-baseline] metrics saved to ${OUT_DIR}/metrics.json"
