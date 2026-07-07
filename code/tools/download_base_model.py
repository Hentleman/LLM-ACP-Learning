#tool\download_base_model.py

# 下载 Qwen3-0.6B 模型到本地（约 1.4GB）
# Windows 上 modelscope CLI 可能不可用，使用 Python API 下载
from modelscope import snapshot_download
model_dir = snapshot_download('Qwen/Qwen3-0.6B', cache_dir='./models')
print(f'模型已下载到: {model_dir}')

# 如果已下载，直接指定路径
MODEL_PATH = './models/Qwen/Qwen3-0.6B'