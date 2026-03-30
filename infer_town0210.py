import torch
import json
import os
import time
import numpy as np
from PIL import Image
import cv2
import argparse
import gc
import multiprocessing as mp

# --- 1. 导入 DepthAnyVideo 组件 ---
from dav.pipelines.dav_pipeline_town0210 import DAVPipelineTown0210
from dav.models import UNetSpatioTemporalRopeConditionModel
from diffusers import AutoencoderKLTemporalDecoder, FlowMatchEulerDiscreteScheduler
from dav.utils import img_utils

dtype = torch.float16

def process_image_worker(args):
    image_path, target_w, target_h = args
    try:
        img_bgr = cv2.imread(image_path)
        if img_bgr is None: return None
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        # 强制缩放
        img_resized = cv2.resize(img_rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        return img_resized.astype(np.float32) / 255.0
    except Exception as e:
        print(f"错误: 处理 {image_path} 时出错: {e}")
        return None

def run_dav_inference(json_path, image_base_dir, output_root_dir, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        with open(json_path, 'r') as f:
            all_data = json.load(f)
    except Exception as e:
        print(f"错误: 加载 JSON 失败: {e}"); return

    # --- 2. 加载模型 ---
    vae = AutoencoderKLTemporalDecoder.from_pretrained(args.model_base, subfolder="vae")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model_base, subfolder="scheduler")
    unet = UNetSpatioTemporalRopeConditionModel.from_pretrained(args.model_base, subfolder="unet")
    unet_interp = None
    inference_mode = "single" if args.num_models == 1 else "two_stage"
    if inference_mode == "two_stage":
        unet_interp = UNetSpatioTemporalRopeConditionModel.from_pretrained(
            args.model_base, subfolder="unet_interp"
        )

    pipe = DAVPipelineTown0210(vae=vae, unet=unet, unet_interp=unet_interp, scheduler=scheduler)
    pipe = pipe.to(device=device, dtype=dtype)
    pipe.enable_attention_slicing()

    print(f"[推理模式] num_models={args.num_models}, inference_mode={inference_mode}")

    # --- 3. 遍历任务 ---
    clip_counter = 0
    total_clips = sum(len(p) for t in all_data.values() for p in t.values())
    visualize_interval = max(1, (total_clips + args.max_vis - 1) // args.max_vis)

    for town_name, town_data in all_data.items():
        for path_name, path_data in town_data.items():
            for clip_name, frames_data in path_data.items():
                clip_counter += 1
                os.makedirs(output_root_dir, exist_ok=True)
                npy_save_path = os.path.join(output_root_dir, f"{clip_name}_disparity.npy")
                vis_save_path = os.path.join(output_root_dir, f"{clip_name}_combined.mp4")

                if os.path.exists(npy_save_path): continue

                print(f"\n--- Processing {clip_counter}/{total_clips}: {clip_name} ---")
                image_paths = [os.path.join(image_base_dir, f.get("rgb_path")) for f in frames_data]
                
                # 根据参数决定分辨率
                if args.fix_pano_size:
                    target_w, target_h = 1024, 512
                else:
                    # 默认逻辑：根据 resolution 缩放并 64 对齐
                    with Image.open(image_paths[0]) as first_img:
                        orig_w, orig_h = first_img.size
                    scale = args.resolution / orig_w
                    target_w = int(args.resolution)
                    target_h = int(round(orig_h * scale / 64) * 64)

                # --- 加载与推理 ---
                tasks = [(p, target_w, target_h) for p in image_paths]
                with mp.Pool(processes=args.num_workers) as pool:
                    frames_list = pool.map(process_image_worker, tasks)
                
                frames_list = [f for f in frames_list if f is not None]
                if not frames_list: continue

                image_tensor = np.stack(frames_list, axis=0).transpose(0, 3, 1, 2)
                image_tensor = torch.from_numpy(image_tensor).to(device=device, dtype=dtype)

                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                    pipe_out = pipe(
                        image_tensor, num_frames=32, num_overlap_frames=6, 
                        num_interp_frames=16, decode_chunk_size=args.decode_chunk_size, num_inference_steps=3,
                        inference_mode=inference_mode,
                    )
                    # pipe_out = pipe(
                    #     image_tensor, num_frames=32, num_overlap_frames=2, 
                    #     num_interp_frames=6, decode_chunk_size=args.decode_chunk_size, num_inference_steps=3,
                    #     inference_mode=inference_mode,
                    # )
                    # import pdb; pdb.set_trace()

                # 保存结果
                res_1channel = pipe_out.disparity
                c_min, c_max = res_1channel.min(), res_1channel.max()
                norm_disp = (res_1channel - c_min) / (c_max - c_min) if c_max > c_min else np.zeros_like(res_1channel)
                np.save(npy_save_path, norm_disp.astype(np.float32))

                # 可视化
                if (clip_counter - 1) % visualize_interval == 0:
                    depth_colored = pipe_out.disparity_colored 
                    rgb_images = (np.stack(frames_list, axis=0) * 255).astype(np.uint8)
                    combined = [np.concatenate([rgb, depth], axis=0) for rgb, depth in zip(rgb_images, depth_colored)]
                    img_utils.write_video(vis_save_path, combined, fps=10)

                # del image_tensor, pipe_out, frames_list
                if clip_counter % 10 == 0: torch.cuda.empty_cache()
                # gc.collect()

def extract_file_parameters(json_filename):
    setting = "dynamic" if "dynamic" in json_filename else "static"
    fps_str = next((f for f in ["fps01", "fps10", "fps20", "fps02"] if f in json_filename), "fps_unknown")
    len_str = next((l for l in ["len20", "len50", "len90", "len110"] if l in json_filename), "len_unknown")
    return setting, fps_str, len_str

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DepthAnyVideo Inference")
    parser.add_argument("--json_path", type=str, required=True)
    parser.add_argument("--image_base_dir", type=str, default="/workspace1/songcx/dataset/pvdepth")
    parser.add_argument("--output_root_dir", type=str, default="carla_benchmark_results/dav_pano")
    parser.add_argument("--model_base", type=str, default="hhyangcs/depth-any-video")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--decode_chunk_size", type=int, default=16)
    parser.add_argument("--max_vis", type=int, default=10)
    parser.add_argument(
        "--num_models",
        type=int,
        choices=[1, 2],
        default=2,
        help="1: only use unet for full-sequence inference; 2: use keyframe unet + unet_interp.",
    )
    
    # --- 新增缺失的参数定义 ---
    parser.add_argument("--resolution", type=int, default=1024, help="Target resolution width")
    parser.add_argument("--fix_pano_size", action="store_true", help="Force 1024x512 resolution")
    parser.add_argument("--loop_in", action="store_true", help="Keep memory occupied after finish")

    args = parser.parse_args()

    # # 路径构建
    # json_filename = os.path.basename(args.json_path)
    # setting, fps_str, len_str = extract_file_parameters(json_filename)
    # # 调用推理
    # run_dav_inference(args.json_path, args.image_base_dir, args.output_root_dir, args)

    # 1. 获取文件名中的参数
    json_filename = os.path.basename(args.json_path)
    setting, fps_str, len_str = extract_file_parameters(json_filename)
    
    # 2. 构建子文件夹名称 (town0210 + 分辨率 + 动态/静态 + FPS + 长度)
    # 这里 town0210 是固定的，args.resolution 来自命令行
    mode_tag = "single_model" if args.num_models == 1 else "two_model"
    sub_dir_name = f"town0210_{args.resolution}_{mode_tag}_{setting}_{fps_str}_{len_str}"
    
    # 3. 将子文件夹拼接到指定的根目录
    final_output_dir = os.path.join(args.output_root_dir, sub_dir_name)
    
    print(f"\n[路径检查] 结果将保存至子文件夹: {final_output_dir}")
    
    # 4. 调用推理函数 (使用构建好的 final_output_dir)
    run_dav_inference(args.json_path, args.image_base_dir, final_output_dir, args)

    # 保持活跃逻辑
    if args.loop_in:
        print("\n--- [Keep-Alive 模式] ---")
        try:
            while True: time.sleep(100)
        except KeyboardInterrupt:
            print("退出。")
