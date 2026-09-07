#!/bin/bash
# Table 1 - DebiasFirst reranking of stored SPLADE++ retrieval results on TREC DL19/DL20
# (retrieve_results from the rank_llm_data release, see data/README.md).
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REPO_DIR="${ROOT_DIR}/llm-reranker"
DATA_DIR="${ROOT_DIR}/data"
OUT_DIR="${ROOT_DIR}/outputs"
LOG_DIR="${ROOT_DIR}/logs"

# Model: a Hugging Face repo id (default) or a local checkpoint directory.
MODEL="${MODEL:-JFJFJFen/DebiasFirst-Zephyr7B}"
MODEL_TAG="${MODEL_TAG:-debiasfirst}"

USE_LOGITS=1  # Whether to use FIRST single token logit decoding
USE_ALPHA=1   # Whether to use Alphabetic Identifiers
step_size=10

DATASETS=('dl19' 'dl20')

for DATASET in "${DATASETS[@]}"; do
    echo "Reranking dataset: ${DATASET} with ${MODEL_TAG}"
    mkdir -p "${OUT_DIR}/rerank_results" "${LOG_DIR}"
    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python "${REPO_DIR}/scripts/rerank_llm.py" \
    --model "${MODEL}" \
    --dataset "msmarco" \
    --output_dir "${DATA_DIR}/data/retrieve_results/SPLADE_P_P_ENSEMBLE_DISTIL/retrieve_results_${DATASET}_top100.json" \
    --rerank_output_dir "${OUT_DIR}/rerank_results/rank_${MODEL_TAG}_${DATASET}_step_${step_size}.json" \
    --data_type "beir" \
    --data_dir "${DATA_DIR}/beir" \
    --use_logits "${USE_LOGITS}" \
    --use_alpha "${USE_ALPHA}" \
    --llm_top_k 100 \
    --window_size 20 \
    --step_size ${step_size} \
    --do_batched 1 > "${LOG_DIR}/inference_${MODEL_TAG}_${DATASET}.log" 2>&1
    echo "Done: ${DATASET}"
done
