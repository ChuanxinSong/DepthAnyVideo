#!/bin/bash

# model_name_tag="dav_finetuning"
# model_name_tag="dav_finetuning_sigle_model"
model_name_tag="dav_finetuning_two_modeloverlap_frames6_interp_frames16"

# pred_base_dir="/home/user/songcx/code/DepthAnyVideo/carla_benchmark_results/dav_finetuning"
# pred_base_dir="/home/user/songcx/code/DepthAnyVideo/carla_benchmark_results/dav_finetuning_sigle_model"
# pred_base_dir="/home/user/songcx/code/DepthAnyVideo/carla_benchmark_results/dav_panorama_evaluation"
pred_base_dir="/home/user/songcx/code/DepthAnyVideo/carla_benchmark_results/dav_finetuning_two_modeloverlap_frames6_interp_frames16"



# 目录命名模式:
# original: town0210_1024_dynamic_fps02_len50
# single_model: town0210_1024_single_model_dynamic_fps02_len50
# two_model: town0210_1024_two_model_dynamic_fps02_len50
pred_dir_mode="two_model"


max_depth=80.0 # 999.0 | 80.0 meters
device_id=0

align_methods_list=(
    "scale&shift" 
    # "median"
)

# JSON file
json_files=(
    setting_dynamic_fps02_len50.json
    setting_dynamic_fps10_len90.json
    # setting_dynamic_fps20_len110.json
)


# vvvv --- 2. 修改 for 循环以遍历数组 --- vvvv
# 注意这里的 "${align_methods_list[@]}" 写法
for align_method in "${align_methods_list[@]}"; do
# ^^^^ ----------------------------------- ^^^^
    echo "============================================================"
    echo "Running on GPU ${device_id} for align_method: ${align_method}"
    echo "============================================================"
    
    CUDA_VISIBLE_DEVICES=${device_id} python eval_alone.py \
        --json_files "${json_files[@]}" \
        --json_base_dir "/workspace1/songcx/dataset/pvdepth/test_benchmark" \
        --pred_base_dir "${pred_base_dir}" \
        --gt_root "/workspace1/songcx/dataset/pvdepth" \
        --model_name_tag "${model_name_tag}" \
        --town_name "town0210" \
        --resolution 1024 \
        --pred_dir_mode "${pred_dir_mode}" \
        --align_method "${align_method}" \
        --max_depth "${max_depth}"
done

echo "All evaluations finished."
