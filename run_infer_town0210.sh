#!/bin/bash

# --- 1. 基础配置 ---
DECODE_CHUNK_SIZE=8  # DAV 显存占用较大，建议根据显存调整（如 8 或 16）
NUM_WORKERS=8
IMAGE_BASE_DIR="/workspace1/songcx/dataset/pvdepth"

# --- 2. 模型路径 (替换原来的 UNET_PATH) ---
# 这里填写 DepthAnyVideo 的模型权重路径或 HuggingFace ID
# MODEL_BASE="hhyangcs/depth-any-video"
MODEL_BASE="sft_pano_dav_interp_data1/20260330-013315/final_step_2000"

# --- 2.1 推理模式 ---
# 1: 单模型，仅加载 unet，一次输入全部帧直接推理
# 2: 双模型，先关键帧再用 unet_interp 插值
NUM_MODELS=2


# --- 3. 输出目录 ---
# OUTPUT_ROOT_DIR="carla_benchmark_results/dav_panorama_evaluation"
# OUTPUT_ROOT_DIR="carla_benchmark_results/dav_finetuning_sigle_model"
# OUTPUT_ROOT_DIR="carla_benchmark_results/dav_finetuning_two_model_num_frames32_overlap_frames3_interp_frames6"
OUTPUT_ROOT_DIR="carla_benchmark_results/dav_finetuning_two_modeloverlap_frames6_interp_frames16"



# --- 4. 推理参数控制 ---
# 注意：根据你的要求，DAV 的内部配置（帧数、插帧、去噪步数）在 python 脚本内部已固定
# 我们在这里通过 shell 传递分辨率控制和模型基础路径
RESOLUTION=1024

# 运行管理脚本
# 使用 CUDA_VISIBLE_DEVICES 指定显卡
CUDA_VISIBLE_DEVICES=3 python run_infer_town0210.py \
    --output_root_dir "${OUTPUT_ROOT_DIR}" \
    --resolution "${RESOLUTION}" \
    --model_base "${MODEL_BASE}" \
    --num_models "${NUM_MODELS}" \
    --num_workers "${NUM_WORKERS}" \
    --image_base_dir "${IMAGE_BASE_DIR}" \
    --decode_chunk_size "${DECODE_CHUNK_SIZE}" \
    --fix_pano_size \
    --loop_in

# 说明：
# --fix_pano_size: 触发 Python 脚本中将尺寸强制固定为 1024x512 的逻辑
# --loop_in: 保持原有的推理结束后保持显存占用的逻辑
# --num_models:
#   1 表示只使用 `unet` 做全帧推理
#   2 表示使用 `unet + unet_interp` 做关键帧 + 插值推理
