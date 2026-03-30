import os
import glob
import numpy as np
from tqdm import tqdm

from utils import vis_sequence_depth, save_video


def process_npy_folder(input_dir, fps=20):
    """
    批量处理文件夹下的 *_distance.npy 文件：
    1. 加载 distance
    2. 转换为 disparity
    3. 可视化
    4. 保存为 mp4
    """
    # 检查输入目录
    if not os.path.exists(input_dir):
        print(f"错误: 文件夹不存在: {input_dir}")
        return

    # 创建输出目录 (在原目录下新建 vis_disparity 文件夹)
    output_dir = os.path.join(input_dir, "vis_disparity")
    os.makedirs(output_dir, exist_ok=True)
    
    # 查找所有符合条件的文件
    search_pattern = os.path.join(input_dir, "*_disparity.npy")
    npy_files = glob.glob(search_pattern)
    
    print(f"在 {input_dir} 中找到 {len(npy_files)} 个 .npy 文件。")
    print(f"结果将保存到: {output_dir}")

    for npy_path in tqdm(npy_files, desc="Processing"):
        try:
            # 1. 加载数据 [T, H, W]
            disparity = np.load(npy_path)
            
            # # 2. 转换为视差 (Disparity = 1 / Depth)
            # # 添加 epsilon 防止除以 0
            # disparity = 1.0 / (distances + 1e-6)
            
            # # 处理可能的无效值 (NaN/Inf)
            # disparity = np.nan_to_num(disparity, nan=0.0, posinf=0.0, neginf=0.0)
            
            # 3. 可视化
            # vis_sequence_depth 会自动归一化并映射颜色
            # 返回: [T, H, W, 3] (RGB)
            vis_frames = vis_sequence_depth(disparity)
            
            # 4. 保存视频
            file_name = os.path.basename(npy_path)
            # 将 _distance.npy 替换为 _disparity_vis.mp4
            save_name = file_name.replace("_disparity.npy", "_disparity_vis.mp4")
            save_path = os.path.join(output_dir, save_name)
            
            save_video(vis_frames, save_path, fps=fps)
            
        except Exception as e:
            print(f"\n处理文件失败 {npy_path}: {e}")

if __name__ == "__main__":
    # 配置您的文件夹路径
    TARGET_DIR = "/home/user/songcx/code/DepthCrafter/carla_benchmark_results/sft_spatial_w_cube_temporal_fusion_20k/town0210_1024_dynamic_fps02_len50"
    
    # 运行
    process_npy_folder(TARGET_DIR, fps=20) # FPS 可根据需要调整