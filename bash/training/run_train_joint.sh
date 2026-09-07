#!/bin/bash
# Trains the released DebiasFirst model (IPS positional calibration + language-modeling
# objective + position-aware augmented data). Produces
# checkpoints/joint_ips_weighted_double_unbiased_shuffle3_without_original_ips_pi_multi_pj_ri_plus_rj/step_900
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REPO_DIR="${ROOT_DIR}/llm-reranker"
DATA_DIR="${ROOT_DIR}/data"
CKPT_DIR="${ROOT_DIR}/checkpoints"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

output_name="joint_ips_weighted_double_unbiased_shuffle3_without_original_ips_pi_multi_pj_ri_plus_rj"

BASE_MODEL="${BASE_MODEL:-HuggingFaceH4/zephyr-7b-beta}"  # HF repo id or local dir
OUTPUT_DIR="${CKPT_DIR}/${output_name}"

TRAIN_DATA_PATH="${DATA_DIR}/training/rank_zephyr_training_data_alpha/rank_zephyr_training_data_alpha_unbiased_shuffle3_without_original.jsonl"
EVAL_DATA_PATH="${DATA_DIR}/training/evaluation_data_alpha/evaluation_data_alpha.jsonl"
BEIR_DATA_DIR="${DATA_DIR}/beir/"

# Needs >= 2 GPUs: ZeRO-3 cannot shard with a single process. NUM_GPU defaults to the
# paper's 8; set it to the number of GPUs you have.
cd "${REPO_DIR}"
accelerate launch --num_processes "${NUM_GPU:-8}" \
    --config_file train_configs/accel_config_deepspeed.yaml scripts/train_ranking.py \
    --model_name_or_path "${BASE_MODEL}" \
    --train_dataset_path "${TRAIN_DATA_PATH}" \
    --eval_dataset_path "${EVAL_DATA_PATH}" \
    --beir_data_path "${BEIR_DATA_DIR}" \
    --per_device_eval_batch_size 1 \
    --num_train_epochs 2 \
    --max_train_steps 1000 \
    --seed 42 \
    --per_device_train_batch_size 2 \
    --eval_steps 100 \
    --gradient_checkpointing \
    --gradient_accumulation_steps 16 \
    --lr_scheduler_type cosine \
    --num_warmup_steps 50 \
    --output_dir "${OUTPUT_DIR}" \
    --noisy_embedding_alpha 5 \
    --ranking_loss "ips_ranknet_loss" \
    --weighted \
    --with_tracking \
    --checkpointing_steps 300 \
    --objective combined \
    --ips_type "double" > "${LOG_DIR}/training_${output_name}.log" 2>&1
