#!/bin/bash

set -euo pipefail

MODEL_BASE="hhyangcs/depth-any-video"
JSON_ROOT="/workspace1/songcx/dataset/pvdepth"
H5_DATA_ROOT="/workspace/songcx/dataset/pvdepth_h5"
OUTPUT_DIR="./sft_pano_dav_data1"
VALIDATION_JSON="/workspace1/songcx/dataset/pvdepth/test_benchmark/setting_dynamic_fps02_len50.json"
GPU_ID=3

# 按需替换成你实际要训练的 json 列表。
TRAIN_JSONS=(
    "setting_dynamic.json"
)

CUDA_VISIBLE_DEVICES="${GPU_ID}" python train_sft_dav_main.py \
  --model_base "${MODEL_BASE}" \
  --json_root "${JSON_ROOT}" \
  --h5_data_root "${H5_DATA_ROOT}" \
  --train_jsons "${TRAIN_JSONS[@]}" \
  --output_dir "${OUTPUT_DIR}" \
  --num_frames 6 \
  --per_gpu_batch_size 4 \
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
