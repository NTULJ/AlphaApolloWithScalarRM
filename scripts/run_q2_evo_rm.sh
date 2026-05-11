#!/usr/bin/env bash
# Q2 evolution WITH scalar RM (ArmoRM).
# Same propose-judge-update loop as evo_no_rm, but rm.enabled=true so the
# Ray-managed ScalarRewardModel actor scores each (question, policy_solution)
# trace per round and gets blended with the LLM-judge majority vote into the
# value written to NDimensionalMemory.

set -euo pipefail
set -x

export HYDRA_FULL_ERROR=1
ulimit -n 65535
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

export no_proxy=localhost,127.0.0.1
export NO_PROXY=localhost,127.0.0.1

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/alphaapollo/core/generation:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_EXEC="${PYTHON_EXEC:-python}"
CONFIG_PATH="${CONFIG_PATH:-examples/configs/vllm_informal_math_q2_rm.yaml}"
LOG_DIR="${LOG_DIR:-logs/q2/evo_rm}"

mkdir -p "${LOG_DIR}"

# Ensure a Ray head is up so the detached ScalarRewardModel actor can attach.
if ! ray status >/dev/null 2>&1; then
  ray start --head --num-cpus=80 --num-gpus=4 --disable-usage-stats --include-dashboard=false \
    2>&1 | tee "${LOG_DIR}/ray_start.log"
fi

"${PYTHON_EXEC}" -m alphaapollo.data_preprocess.prepare_evolving_data \
  --data_source math-ai/aime24 --local_dir ./data \
  2>&1 | tee "${LOG_DIR}/prepare_data.log"

"${PYTHON_EXEC}" -m alphaapollo.core.generation.evolving.evolving_main \
  --config "${CONFIG_PATH}" 2>&1 | tee "${LOG_DIR}/evolving.log"

echo "[Q2-evo_rm] outputs under outputs/aime24/q2_evo_rm/"
