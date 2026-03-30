#!/bin/bash

set -euo pipefail

GPU_ID=0
MODEL_BASE="sft_pano_dav_interp_data1/20260329-023336/final_step_20000"
OUTPUT_DIR="./outputs_step20000"

# 示例 1：单张图片
DATA_PATH="./demos/arch_2.jpg"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python run_infer.py \
  --model_base "${MODEL_BASE}" \
  --data_path "${DATA_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --max_resolution 1024

# 示例 2：视频推理，取消下面注释即可
# DATA_PATH="./demos/wooly_mammoth.mp4"
# CUDA_VISIBLE_DEVICES="${GPU_ID}" python run_infer.py \
#   --model_base "${MODEL_BASE}" \
#   --data_path "${DATA_PATH}" \
#   --output_dir "${OUTPUT_DIR}" \
#   --max_resolution 960
