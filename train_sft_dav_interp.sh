#!/bin/bash

set -euo pipefail

MODEL_BASE="sft_pano_dav_data1/20260327-154714/final_step_20000"
KEYFRAME_MODEL_BASE="sft_pano_dav_data1/20260327-154714/final_step_20000"
JSON_ROOT="/workspace1/songcx/dataset/pvdepth"
H5_DATA_ROOT="/workspace/songcx/dataset/pvdepth_h5"
OUTPUT_DIR="./sft_pano_dav_interp_data1"
VALIDATION_JSON="/workspace1/songcx/dataset/pvdepth/test_benchmark/setting_dynamic_fps02_len50.json"
INTERP_INIT_MODE="bundle_unet" # "bundle_interp" 或 "bundle_unet"，分别对应两种不同的插值模型初始化方式，按需选择。
GPU_IDS="2"
NUM_PROCESSES=1
MASTER_PORT=29507

TRAIN_JSONS=(
    "setting_dynamic.json"
)

CUDA_VISIBLE_DEVICES="${GPU_IDS}" torchrun \
  --standalone \
  --nproc_per_node="${NUM_PROCESSES}" \
  --master_port="${MASTER_PORT}" \
  train_sft_dav_interp.py \
  --model_base "${MODEL_BASE}" \
  --keyframe_model_base "${KEYFRAME_MODEL_BASE}" \
  --interp_init_mode "${INTERP_INIT_MODE}" \
  --json_root "${JSON_ROOT}" \
  --h5_data_root "${H5_DATA_ROOT}" \
  --train_jsons "${TRAIN_JSONS[@]}" \
  --output_dir "${OUTPUT_DIR}" \
  --num_frames 16 \
  --per_gpu_batch_size 2 \
  --gradient_accumulation_steps 2 \
  --num_workers 8 \
  --learning_rate 5e-6 \
  --num_train_epochs 20 \
  --mixed_precision "bf16" \
  --width 640 \
  --height 320 \
  --checkpointing_steps 500 \
  --logging_steps 10 \
  --validation_steps 1000 \
  --num_validation_images 1 \
  --validation_json "${VALIDATION_JSON}" \
  --no_validation

#  --gradient_checkpointing
# INTERP_INIT_MODE="bundle_unet"
