#!/bin/bash
# IPS propensity estimation, step 1 (paper Sec. 5): rerank 10 shuffled copies of the
# MS MARCO 20k-query / top-20 retrieval lists with the (biased) FIRST reranker.
# The retrieval->rerank position transitions are then counted by run_calculate_ips.sh.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REPO_DIR="${ROOT_DIR}/llm-reranker"
DATA_DIR="${ROOT_DIR}/data"
OUT_DIR="${ROOT_DIR}/outputs"
LOG_DIR="${ROOT_DIR}/logs"

# Propensities are estimated with the biased baseline reranker (default: FIRST).
# Model: a Hugging Face repo id (default) or a local checkpoint directory.
MODEL="${MODEL:-rryisthebest/First_Model}"
MODEL_TAG="${MODEL_TAG:-first_model}"

USE_LOGITS=1  # Whether to use FIRST single token logit decoding
USE_ALPHA=1   # Whether to use Alphabetic Identifiers
step_size=20

RETRIEVE_DIR="${DATA_DIR}/msmarco/ips_retrieve_results_20k_queries"
RERANK_DIR="${OUT_DIR}/msmarco/ips_rerank_results/${MODEL_TAG}"
mkdir -p "${RERANK_DIR}" "${LOG_DIR}"

for index in 0 1 2 3 4 5 6 7 8 9; do
    echo "Reranking shuffle ${index} with ${MODEL_TAG}"
    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python "${REPO_DIR}/scripts/rerank_llm.py" \
    --model "${MODEL}" \
    --dataset "msmarco" \
    --output_dir "${RETRIEVE_DIR}/msmarco_passage_queries20000_passages20_shuffle_${index}.json" \
    --rerank_output_dir "${RERANK_DIR}/msmarco_passage_queries20000_passages20_shuffle_${index}.json" \
    --data_type "beir" \
    --data_dir "${DATA_DIR}/beir" \
    --use_logits "${USE_LOGITS}" \
    --use_alpha "${USE_ALPHA}" \
    --llm_top_k 20 \
    --window_size 20 \
    --step_size ${step_size} \
    --do_batched 1 \
    --logits_value 0 > "${LOG_DIR}/ips_rerank_${MODEL_TAG}_shuffle_${index}.log" 2>&1
    echo "Done: shuffle ${index}"
done
