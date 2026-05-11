#!/usr/bin/env bash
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

PYTHON_EXEC="${PYTHON_EXEC:-python}"

MODEL_PATH="${MODEL_PATH:-/workspace/s/ddn/gemini/gemini-sharedata/space/wqmu4k88unnm/Models/Qwen/Qwen2.5-7B-Instruct}"

SEED="${SEED:-0}"
TOPP="${TOPP:-0.95}"
TOPK="${TOPK:-20}"
TEMPERATURE="${TEMPERATURE:-0.6}"
BASE_OUT_DIR="${OUT_DIR:-outputs/q1}"
BASE_LOG_DIR="${LOG_DIR:-logs/q1}"

MODE="${MODE:-alphaapollo}"

if [[ "${MODE}" == "alphaapollo" ]]; then
  RUN_NAME="tool"
  ENABLE_PYTHON_CODE=true
  ENABLE_LOCAL_RAG=true
  MAX_STEPS=4
  HISTORY_LENGTH=8
elif [[ "${MODE}" == "notool" ]]; then
  RUN_NAME="notool"
  ENABLE_PYTHON_CODE=false
  ENABLE_LOCAL_RAG=false
  MAX_STEPS=1
  HISTORY_LENGTH=1
else
  echo "Unknown MODE=${MODE}. Use MODE=alphaapollo or MODE=notool."
  exit 1
fi

OUT_DIR="${BASE_OUT_DIR}/seed${SEED}_k${TOPK}_p${TOPP}_temp${TEMPERATURE}/${RUN_NAME}"
LOG_DIR="${BASE_LOG_DIR}/seed${SEED}_k${TOPK}_p${TOPP}_temp${TEMPERATURE}/${RUN_NAME}"
GEN_JSON="${OUT_DIR}/aime24_qwen25_7b_32.json"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

echo "[Q1] MODE=${MODE}"
echo "[Q1] RUN_NAME=${RUN_NAME}"
echo "[Q1] OUT_DIR=${OUT_DIR}"
echo "[Q1] LOG_DIR=${LOG_DIR}"
echo "[Q1] SEED=${SEED}"

"${PYTHON_EXEC}" evaluation/main_generation.py \
  --model-path "${MODEL_PATH}" \
  --out-dir "${OUT_DIR}" \
  --log-dir "${LOG_DIR}" \
  --num-samples 32 \
  --batch-size 30 \
  --cuda-visible-devices "0,1,2,3,4,5,6" \
  --trainer-gpus-per-node 7 \
  --ray-num-cpus 70 \
  --ray-num-gpus 7 \
  --temperature "${TEMPERATURE}" \
  --top-k "${TOPK}" \
  --top-p "${TOPP}" \
  --seed "${SEED}" \
  --prompt-length 2048 \
  --response-length 8192 \
  --max-num-batched-tokens 16384 \
  --max-steps "${MAX_STEPS}" \
  --history-length "${HISTORY_LENGTH}" \
  --enable-python-code "${ENABLE_PYTHON_CODE}" \
  --enable-local-rag "${ENABLE_LOCAL_RAG}" \
  --env-worker-cpus 1.0 \
  --stop-ray-after-run false

if [[ ! -s "${GEN_JSON}" ]]; then
  echo "[ERROR] generation output not found or empty: ${GEN_JSON}"
  exit 1
fi

# NUM_LINES="$(wc -l < "${GEN_JSON}")"
# echo "[Q1] generation records: ${NUM_LINES}"

# if [[ "${NUM_LINES}" -ne 30 ]]; then
#   echo "[WARN] expected 30 AIME24 records, got ${NUM_LINES}"
# fi

# "${PYTHON_EXEC}" evaluation/main_eval.py \
#   --input "${GEN_JSON}" \
#   --output-dir "${OUT_DIR}" \
#   --k 32 \
#   --strict-k true 

echo "[Q1] metrics saved to ${OUT_DIR}/metrics.json"