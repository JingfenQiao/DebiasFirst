#!/bin/bash
# Table 2 - DebiasFirst reranking of RRF fusion retrieval results.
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

DATASETS=('trec-covid' 'fiqa' 'dbpedia-entity' 'scidocs' 'scifact' 'nfcorpus' 'msmarco' 'nq' 'hotpotqa' 'climate-fever' 'dl2019' 'dl2020')

for DATASET in "${DATASETS[@]}"; do
    echo "Reranking dataset: ${DATASET} with ${MODEL_TAG}"
    mkdir -p "${OUT_DIR}/beir/${DATASET}" "${LOG_DIR}"
    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python "${REPO_DIR}/scripts/rerank_llm.py" \
    --model "${MODEL}" \
    --dataset "${DATASET}" \
    --output_dir "${DATA_DIR}/beir/${DATASET}/first_fusion_rank_100.json" \
    --rerank_output_dir "${OUT_DIR}/beir/${DATASET}/fusion_rank_${MODEL_TAG}_steps${step_size}.json" \
    --data_type "beir" \
    --data_dir "${DATA_DIR}/beir" \
    --use_logits "${USE_LOGITS}" \
    --use_alpha "${USE_ALPHA}" \
    --llm_top_k 100 \
    --window_size 20 \
    --step_size ${step_size} \
    --do_batched 1 \
    --logits_value 0 > "${LOG_DIR}/inference_${MODEL_TAG}_${DATASET}_fusion_steps${step_size}.log" 2>&1
    echo "Done: ${DATASET}"
done
