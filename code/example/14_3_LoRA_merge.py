#example\14_3_LoRA_merge.py

import sys
import subprocess
import glob

# 自动查找最新的 LoRA checkpoint（排除已合并的目录）
all_ckpts = sorted(glob.glob("output/Qwen3-0.6B/*/checkpoint-*"))
ckpts = [c for c in all_ckpts if not c.endswith('-merged')]

if not ckpts:
    print("未找到 checkpoint，请先运行 Section 6.2 的训练命令。")
else:
    latest_ckpt = ckpts[-1]
    print(f"找到 checkpoint：{latest_ckpt}")
    print(f"开始合并 LoRA 参数...")
    cmd = f'py -m swift.cli.export --adapters "{str.replace(latest_ckpt, " ", "%20")}" --merge_lora true'
    subprocess.run(cmd, shell=True)