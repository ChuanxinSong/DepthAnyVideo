#!/bin/bash

set -euo pipefail

# 默认示例：导出当前这次二阶段训练的 milestone-20000
CHECKPOINT_DIR="sft_pano_dav_interp_data1/20260330-013315/checkpoint-2000"
MODEL_BASE="sft_pano_dav_data1/20260327-154714/final_step_20000"

# 方式 1：只导出当前 checkpoint 对应的 unet_interp，默认会生成：
# sft_pano_dav_interp_data1/20260329-023336/unet_interp_step_20000
# python export_unet_from_checkpoint.py \
#   --checkpoint_dir "${CHECKPOINT_DIR}" \
#   --model_base "${MODEL_BASE}" \
#   --target_subfolder "unet_interp"

# 方式 2：直接导出成一整套可推理目录。
# 例如会生成：
# sft_pano_dav_interp_data1/20260329-023336/final_step_20000/{vae,scheduler,unet,unet_interp}
#
python export_unet_from_checkpoint.py \
  --checkpoint_dir "${CHECKPOINT_DIR}" \
  --model_base "${MODEL_BASE}" \
  --target_subfolder "unet_interp" \
  --bundle_output_dir "sft_pano_dav_interp_data1/20260330-013315/final_step_2000"
