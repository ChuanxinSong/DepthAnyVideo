import os
import os.path as osp
import numpy as np
import cv2
import json
import logging
import csv
from typing import Dict, Any, Tuple
import argparse # 1. 导入 argparse
from concurrent.futures import ThreadPoolExecutor # <--- 1. 添加这个
from depth import depth_evaluation 
import pdb
import re
from tqdm import tqdm

# --- 全局评估设置 (这些很少改变) ---
EVAL_KWARGS = {
    # "max_depth": 999.0, # 最大有效深度
    "max_depth": 80.0, # 最大有效深度
    "use_gpu": True,    # <--- 添加这一行

}
# ------------------------------------


def get_args():
    """ 2. 定义所有命令行参数 """
    parser = argparse.ArgumentParser(description="为视频深度估计模型运行批处理评估。")
    
    # --- 核心参数: JSON文件列表 ---
    parser.add_argument('--json_files', required=True, nargs='+', 
                        help='一个或多个要处理的JSON文件名 (例如: "setting_dynamic_fps01_len20.json" "setting_static_fps01_len20.json")')

    # --- 路径参数 ---
    parser.add_argument('--json_base_dir', type=str, required=True, 
                        help='所有JSON文件所在的基础目录。')
    parser.add_argument('--pred_base_dir', type=str, required=True, 
                        help='预测(Pred)结果的基础目录 (必须与推理脚本的 --output_root_dir 匹配)。')
    parser.add_argument('--gt_root', type=str, required=True, 
                        help='Ground Truth (GT) 数据的根目录。')
    parser.add_argument('--output_dir', type=str, default=None, 
                        help='保存评估结果CSV文件的目录。 (默认: model_name_tag)')

    # --- 路径构建参数 (必须与推理脚本匹配) ---
    parser.add_argument('--model_name_tag', type=str, required=True, 
                        help="用于CSV文件名和逻辑的模型标签 (例如 'depthcrafter_finetune_2k')。")
    parser.add_argument('--town_name', type=str, default="town0210", 
                        help="用于构建Pred路径的Town名称 (来自推理脚本, 默认: 'town0210')")
    parser.add_argument('--resolution', type=int, default=1024, 
                        help="用于构建Pred路径的分辨率 (来自推理脚本, 默认: 1024)")
    parser.add_argument(
        '--pred_dir_mode',
        type=str,
        default="original",
        choices=['original', 'single_model', 'two_model', 'single', 'two'],
        help="预测结果目录命名模式: original 对应旧格式，single_model/two_model 对应新格式。",
    )

    # --- 评估设置参数 ---
    parser.add_argument('--align_method', type=str, default="median", 
                        choices=['median', 'scale&shift', 'scale', 'metric'],
                        help='评估时使用的对齐方法 (默认: "median")')
    
    parser.add_argument('--save_error_maps', action='store_true', 
                          help='如果设置, 将为每个 clip 保存平均和逐帧的 error map')
    
    parser.add_argument('--max_depth', type=float, default=999.0,
                        help='评估时使用的最大有效深度 (默认: 999.0)')
    
    return parser.parse_args()


def extract_file_parameters(json_filename):
    """ (已修改) 从文件名中提取 setting, fps_str, 和 len_str 参数 (使用正则表达式)。 """

    # 1. 提取 setting (逻辑不变)
    setting = "unknown"
    if "dynamic" in json_filename:
        setting = "dynamic"
    elif "static" in json_filename:
        setting = "static"

    # 2. 提取 fps_str (例如: "fps01", "fps10", "fps05")
    # re.search() 会查找模式 'fps' 后面跟着一个或多个数字 (\d+)
    fps_match = re.search(r'fps(\d+)', json_filename)

    # 如果找到了匹配项, fps_match.group(0) 是完整的匹配 (如 "fps01")
    # 如果没找到, fps_match 将是 None
    fps_str = fps_match.group(0) if fps_match else "fps_unknown"

    # 3. 提取 len_str (例如: "len20", "len90", "len30")
    # 逻辑同上
    len_match = re.search(r'len(\d+)', json_filename)
    len_str = len_match.group(0) if len_match else "len_unknown"

    return setting, fps_str, len_str


def normalize_pred_dir_mode(pred_dir_mode: str) -> str:
    if pred_dir_mode == "single":
        return "single_model"
    if pred_dir_mode == "two":
        return "two_model"
    return pred_dir_mode


def build_pred_dir_suffix(args: argparse.Namespace, setting: str, fps_str: str, len_str: str) -> str:
    pred_dir_mode = normalize_pred_dir_mode(args.pred_dir_mode)
    if pred_dir_mode == "original":
        return f"{args.town_name}_{args.resolution}_{setting}_{fps_str}_{len_str}"
    return f"{args.town_name}_{args.resolution}_{pred_dir_mode}_{setting}_{fps_str}_{len_str}"


def depth2disparity(depth, return_mask=False):
    """ (无需更改) """
    if isinstance(depth, np.ndarray):
        disparity = np.zeros_like(depth)
    non_negtive_mask = depth > 0
    disparity[non_negtive_mask] = 1.0 / depth[non_negtive_mask]
    if return_mask:
        return disparity, non_negtive_mask
    else:
        return disparity
    

def write_csv(filename: str, metrics: Dict[str, Any]):
    """ 将指标字典写入CSV文件，保留小数点后3位 """
    for k, v in metrics.items():
        if isinstance(v, np.ndarray):
            v = v.item()
        if isinstance(v, float):
            v = round(v, 3)  # 四舍五入到3位小数
        elif not isinstance(v, (int, float, str)):
            v = str(v)
        metrics[k] = v

    try:
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(metrics.keys())
            writer.writerow(metrics.values())
        print(f"成功将指标保存到: {filename}")
    except Exception as e:
        print(f"写入CSV失败: {e}")

def load_npy_file(path: str) -> np.ndarray:
    """ 一个简单的辅助函数，用于被多线程调用。 """
    return np.load(path)


# --- 3. 重构的主评估逻辑 ---

def run_evaluation(json_split_file: str, pred_root_dir: str, output_csv_file: str, args: argparse.Namespace):
    """
    (已修改) 为单个JSON split文件和对应的Pred目录运行评估。
    现在从 'args' 对象中获取 GT_ROOT, MODEL_NAME_TAG, 和 ALIGN_METHOD。
    """
    
    logger = logging.getLogger("videodepth-eval-standalone")
    # --- 步骤 1: 根据 JSON 收集 GT 和 Pred 路径 ---
    if not osp.exists(json_split_file):
        logger.error(f"JSON split file not found: {json_split_file}")
        return False 

    logger.info(f"--- 开始评估: {args.model_name_tag} (JSON: {osp.basename(json_split_file)}) ---")
    logger.info(f"从 JSON 加载 clips: {json_split_file}")
    logger.info(f"使用 Pred 目录: {pred_root_dir}")
    
    with open(json_split_file, 'r') as f:
        all_data = json.load(f)

    seq_list = []
    gt_paths = {} 
    pred_paths = {}

    for town_name, town_data in all_data.items():
        for path_name, path_data in town_data.items():
            for clip_name, frames_data in path_data.items():
                
                seq_name = clip_name
                
                # 1. 收集GT路径 
                clip_gt_paths = []
                for frame in frames_data:
                    gt_p = frame.get('depth_path')
                    if not gt_p:
                        # logger.warning(f"Clip {seq_name} 中某帧缺少 'depth_path'。跳过此 Clip。")
                        # valid_frames = False
                        # break
                        err_msg = f"【评估终止】JSON 文件在 clip '{seq_name}' 的某帧中缺少 'depth_path' 键。数据: {frame}"
                        logger.error(err_msg)
                        raise KeyError(err_msg)
                    
                    clip_gt_paths.append(osp.join(args.gt_root, gt_p))
                
                if not clip_gt_paths:
                    continue

                # 2. 构造预测文件路径 
                pred_suffix = f"{seq_name}_depth.npy" 
                
                if "da-2" in args.model_name_tag:
                    pred_suffix = f"{seq_name}_distance.npy"
                elif "depthcrafter" in args.model_name_tag:
                    pred_suffix = f"{seq_name}_disparity.npy" 
                elif "mapanything" in args.model_name_tag:
                    pred_suffix = f"{seq_name}_distance.npy"
                elif "video_depth_anything" in args.model_name_tag:
                    pred_suffix = f"{seq_name}_disparity.npy"
                elif "dav" in args.model_name_tag:
                    pred_suffix = f"{seq_name}_disparity.npy"
                pred_path = osp.join(pred_root_dir, pred_suffix)

                # 3. 检查文件是否存在
                if not osp.exists(pred_path):
                    # logger.warning(f"预测文件未找到, 跳过: {pred_path}")
                    # continue
                    err_msg = f"【评估终止】预测文件未找到: {pred_path}"
                    logger.error(err_msg)
                    raise FileNotFoundError(err_msg)
                # *** 更改 3: 任何 GT 文件未找到, 立即报错 (并报告哪个文件) ***
                missing_gts = [p for p in clip_gt_paths if not osp.exists(p)]
                if missing_gts:
                    err_msg = f"【评估终止】在 clip '{seq_name}' 中有 {len(missing_gts)} 个 Ground Truth 文件未找到。第一个缺失: {missing_gts[0]}"
                    logger.error(err_msg)
                    raise FileNotFoundError(err_msg)
                # if not all(osp.exists(p) for p in clip_gt_paths):
                #     logger.warning(f"部分 GT 文件未找到 (例如 {clip_gt_paths[0]}), 跳过 {seq_name}.")
                #     continue
                
                seq_list.append(seq_name)
                gt_paths[seq_name] = clip_gt_paths
                pred_paths[seq_name] = pred_path

    if not seq_list:
        logger.error(f"在 {json_split_file} 中没有找到有效的序列。")
        return False 

    # --- 步骤 2: 设置评估参数 (使用 args.align_method) ---
    depth_evaluation_kwargs = EVAL_KWARGS.copy()
    # import pdb; pdb.set_trace()
    depth_evaluation_kwargs["max_depth"] = args.max_depth
    
    if args.align_method == "scale&shift":
        depth_evaluation_kwargs["align_with_lad2"] = True
    elif args.align_method == "scale":
        depth_evaluation_kwargs["align_with_scale"] = True
    elif args.align_method == "metric":
        depth_evaluation_kwargs["metric_scale"] = True
    else:
        # 默认是 "median"，在else中处理
        logger.info(f"使用 {args.align_method} 对齐 (默认设置)")

    gathered_depth_metrics = [] 
    # pdb.set_trace()
    

    error_maps_base_dir = None
    if args.save_error_maps:
        # 从CSV路径派生出 error map 目录
        # 例如: /path/to/output/static_fps01.csv -> /path/to/output/static_fps01
        run_output_name = osp.splitext(osp.basename(output_csv_file))[0]
        csv_dir = osp.dirname(output_csv_file) 
        error_maps_base_dir = osp.join(csv_dir, run_output_name)
        # import pdb; pdb.set_trace()
        
        # 在这里一次性创建目录
        os.makedirs(error_maps_base_dir, exist_ok=True)
        logger.info(f"Error maps 将被保存到: {error_maps_base_dir}")

    logger.info(f"开始评估, 总共 {len(seq_list)} 个序列")
    
    # --- 步骤 3: 循环评估每个序列 ---
    # for idx_seq, seq in enumerate(seq_list, start=1):
    for idx_seq, seq in enumerate(tqdm(seq_list, desc=f"Evaluating {osp.basename(json_split_file)}"), start=1):
        seq_gt_paths = gt_paths[seq]
        seq_pd_path = pred_paths[seq] 
        
        # gt_depth = np.stack(
        #     [np.load(gt_path) for gt_path in seq_gt_paths], 
        #     axis=0
        # ) 
        gt_depth_list = []
        # 使用线程池来并行加载文件
        with ThreadPoolExecutor(max_workers=8) as executor:
            # executor.map 会保持原始 seq_gt_paths 的顺序
            gt_depth_list = list(executor.map(load_npy_file, seq_gt_paths))
            
        gt_depth = np.stack(gt_depth_list, axis=0)
            
        print(f"Loading file: {seq_pd_path}")
        pr_depth_stack = np.load(seq_pd_path) 
        if "disparity" in seq_pd_path:
            depth_evaluation_kwargs["disp_input"] = True
        else:
            depth_evaluation_kwargs["disp_input"] = False

        # import pdb; pdb.set_trace()
        assert len(pr_depth_stack) == len(gt_depth), \
            f"帧数不匹配 {seq}: Pred ({len(pr_depth_stack)}) vs GT ({len(gt_depth)})"
            
        gt_h, gt_w = gt_depth.shape[1], gt_depth.shape[2]
        
        pr_depth_resized_list = []
        for frame_idx in range(len(pr_depth_stack)):
            pred_frame = pr_depth_stack[frame_idx]
            resized_frame = cv2.resize(
                pred_frame,
                (gt_w, gt_h), 
                interpolation=cv2.INTER_NEAREST,
            )
            pr_depth_resized_list.append(resized_frame)
        
        pr_depth = np.stack(pr_depth_resized_list, axis=0)
        
        depth_results, depth_error_parity_map_full, predict_depth_map_full, gt_depth_map_full = depth_evaluation(
            pr_depth, 
            gt_depth, 
            **depth_evaluation_kwargs
        )
        gathered_depth_metrics.append(depth_results)

        # if args.save_error_maps:
        if args.save_error_maps and error_maps_base_dir is not None:
        # 保存error map
            # error_maps_save_dir = osp.join(args.output_dir, "error_maps")
            error_maps_save_dir = error_maps_base_dir 
            error_map_np = depth_error_parity_map_full.cpu().numpy()
            # import pdb; pdb.set_trace()

            # (1) 找到这个 clip 的全局最大误差，并添加 epsilon 防止除零
            eps = np.finfo(float).eps
            # clip_max_error = np.max(error_map_np)
            clip_max_error = np.percentile(error_map_np, 98) 
            if clip_max_error == 0: clip_max_error = eps # 防止分位数为0

            # 按 clip 保存一张平均误差图
            mean_error_map = np.mean(error_map_np, axis=0)  # 对时间维求平均
            mean_error_map_vis = (np.clip(mean_error_map / (clip_max_error + eps), 0, 1) * 255).astype(np.uint8)
            mean_error_map_vis_color = cv2.applyColorMap(mean_error_map_vis, cv2.COLORMAP_VIRIDIS)

            cv2.imwrite(osp.join(error_maps_save_dir, f"{seq}_error_map.png"), mean_error_map_vis_color)

            # 如果想保存每一帧的误差图，可以这样：
            frame_dir = osp.join(error_maps_save_dir, seq)
            os.makedirs(frame_dir, exist_ok=True)
            for i in range(error_map_np.shape[0]):
                frame_err = error_map_np[i]

                frame_err_vis = (np.clip(frame_err / (clip_max_error + eps), 0, 1) * 255).astype(np.uint8)
                frame_err_vis_color = cv2.applyColorMap(frame_err_vis, cv2.COLORMAP_VIRIDIS)
                cv2.imwrite(osp.join(frame_dir, f"frame_{i:04d}.png"), frame_err_vis_color)


    # --- 步骤 4: 聚合结果并保存 ---
    if not gathered_depth_metrics:
        logger.error("没有序列被成功评估。退出。")
        return False

    total_average_metrics = {
        key: np.average(
            [metrics[key] for metrics in gathered_depth_metrics],
            weights=[
                metrics["valid_pixels"] for metrics in gathered_depth_metrics
            ],
        )
        for key in gathered_depth_metrics[0].keys()
        if key != "valid_pixels"
    }

    logger.info(f"--- 评估完成: {args.model_name_tag} (JSON: {osp.basename(json_split_file)}) ---")
    logger.info(f"平均指标: {total_average_metrics}")
    
    write_csv(output_csv_file, total_average_metrics)


def main_loop(args: argparse.Namespace):

    logger = logging.getLogger("videodepth-eval-standalone")

    # (修改) 从 args.json_files 获取列表
    json_filenames_to_run = args.json_files
    
    logger.info(f"=== 开始批处理评估 ===")
    logger.info(f"JSON 基础目录: {args.json_base_dir}")
    logger.info(f"Pred 基础目录: {args.pred_base_dir}")
    logger.info(f"模型标签: {args.model_name_tag}")
    logger.info(f"Pred 目录模式: {normalize_pred_dir_mode(args.pred_dir_mode)}")
    logger.info(f"总共要处理 {len(json_filenames_to_run)} 个JSON文件。")

    for json_filename in json_filenames_to_run:
        
        # 1. 构造 JSON 文件的完整路径 (使用 args.json_base_dir)
        json_full_path = osp.join(args.json_base_dir, json_filename)
                
        # 2. 从文件名解析参数
        setting, fps_str, len_str = extract_file_parameters(json_filename)
        # pdb.set_trace()
        
        assert setting != "unknown" and fps_str != "fps_unknown" and len_str != "len_unknown", \
            f"无法从 {json_filename} 解析参数"
            
        # 3. 重构 Pred 目录的完整路径 (使用 args.pred_base_dir, args.town_name, args.resolution)
        pred_dir_suffix = build_pred_dir_suffix(args, setting, fps_str, len_str)
        pred_full_path = osp.join(args.pred_base_dir, pred_dir_suffix)
        
        # 4. 构造唯一的输出 CSV 文件名 (使用 args.model_name_tag, args.output_dir, args.align_method)
        # output_csv_filename = f"{setting}_{fps_str}_{len_str}-metric-{args.align_method}.csv"
        current_max_depth = args.max_depth
        output_csv_filename = f"{setting}_{fps_str}_{len_str}-metric-{args.align_method}_maxdepth{current_max_depth}.csv"
        output_csv_full_path = osp.join(args.output_dir, output_csv_filename)
        
        print("\n" + "="*80) # 打印分割线
        
        # 5. 运行评估 (传递 args 对象)
        run_evaluation(
            json_full_path, 
            pred_full_path, 
            output_csv_full_path, 
            args  # 传递完整的 args 对象
        )

    print("="*80)
    logger.info(f"=== 批处理评估完成 ===")


# 4. 修改主执行入口
def main():
    """
    新的主函数：获取参数，设置日志，然后运行主循环。
    """
    # 首先获取参数
    args = get_args()
    
    # 设置日志
    logger = logging.getLogger("videodepth-eval-standalone")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    if args.output_dir is None:
        args.output_dir = args.model_name_tag + "_metric"
    
    # 检查并创建输出目录
    if not osp.exists(args.output_dir):
        logger.info(f"输出目录 {args.output_dir} 不存在，正在创建...")
        os.makedirs(args.output_dir, exist_ok=True)
        
    # 运行主循环
    main_loop(args)

if __name__ == "__main__":
    main()
