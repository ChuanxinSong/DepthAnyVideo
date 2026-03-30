# 文件名: run_infer_town0210.py
import subprocess
import argparse
import sys
import os
from datetime import datetime

# --- 1. 定义要处理的 JSON 文件路径 (根据你的实际环境修改) ---
JSON_FILES_TO_PROCESS = [
    "/workspace1/songcx/dataset/pvdepth/test_benchmark/setting_dynamic_fps02_len50.json",
    "/workspace1/songcx/dataset/pvdepth/test_benchmark/setting_dynamic_fps10_len90.json",
    # "/workspace1/songcx/dataset/pvdepth/test_benchmark/setting_dynamic_fps20_len110.json",
]

# --- 2. 修改为主 Python 脚本名称 ---
# 确保这个名字对应你上一轮保存的 DepthAnyVideo 推理代码
PYTHON_SCRIPT_NAME = "infer_town0210.py"

def main():
    parser = argparse.ArgumentParser(
        description="Manager script to run DepthAnyVideo inference on multiple JSON files.",
        allow_abbrev=False 
    )

    parser.add_argument("--json_path", help="Ignored and overridden by internal list.")
    parser.add_argument(
        "--loop_in", 
        action="store_true", 
        help="Passed ONLY to the final script in the batch."
    )

    known_args, passthrough_args = parser.parse_known_args()
    is_loop_in_requested = known_args.loop_in

    print(f"开始处理 {len(JSON_FILES_TO_PROCESS)} 个任务 (模型: DepthAnyVideo)")
    print(f"通用参数: {' '.join(passthrough_args)}")
    print("-" * 60)

    for i, json_path in enumerate(JSON_FILES_TO_PROCESS):
        print(f"\n>>> [任务 {i+1}/{len(JSON_FILES_TO_PROCESS)}] 正在处理: {json_path}")
        
        # 构建命令
        cmd = [
            "python", 
            PYTHON_SCRIPT_NAME,
            "--json_path", json_path
        ] + passthrough_args

        # 最后一个任务处理 loop_in 逻辑
        if i == len(JSON_FILES_TO_PROCESS) - 1 and is_loop_in_requested:
            cmd.append("--loop_in")

        print(f"执行命令: {' '.join(cmd)}")
        
        try:
            subprocess.run(cmd, check=True, text=True)
            print(f">>> 任务 {i+1} 已完成")
        except subprocess.CalledProcessError:
            print(f"错误: 处理 {json_path} 时失败，脚本停止。")
            sys.exit(1)

    print("\n全部处理完毕！")

if __name__ == "__main__":
    main()