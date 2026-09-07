#!/bin/bash
# IPS propensity estimation, step 2 (paper Sec. 5): count retrieval->rerank position
# transitions over the shuffled reranking runs from run_ips_rerank_shuffles.sh and
# compute the inverse-propensity matrix used by the ips_* training losses.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REPO_DIR="${ROOT_DIR}/llm-reranker"
DATA_DIR="${ROOT_DIR}/data"
OUT_DIR="${ROOT_DIR}/outputs"
LOG_DIR="${ROOT_DIR}/logs"

MODEL_TAG="${MODEL_TAG:-first_model}"   # must match run_ips_rerank_shuffles.sh

RETRIEVE_DIR="${DATA_DIR}/msmarco/ips_retrieve_results_20k_queries"
RERANK_DIR="${OUT_DIR}/msmarco/ips_rerank_results/${MODEL_TAG}"
mkdir -p "${OUT_DIR}/msmarco" "${LOG_DIR}"

python "${REPO_DIR}/scripts/propensity/calculate_ips.py" \
    --retrieval-dir "${RETRIEVE_DIR}" \
    --rerank-dir "${RERANK_DIR}" \
    --n-positions 20 \
    --output-path "${OUT_DIR}/msmarco/ips_matrix_${MODEL_TAG}.npy" \
    > "${LOG_DIR}/calculate_ips_${MODEL_TAG}.log" 2>&1
echo "IPS matrix written to ${OUT_DIR}/msmarco/ips_matrix_${MODEL_TAG}.npy"
