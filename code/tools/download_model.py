#tool\download_model.py
from modelscope import snapshot_download

# 模型在 ModelScope 上的 ID
model_id = "BAAI/bge-small-zh-v1.5" # [reference:3][reference:4]

# 指定模型下载到本地的哪个文件夹
local_dir = "./models/bge-small-zh-v1.5"

# 开始下载
snapshot_download(model_id, local_dir=local_dir)

print(f"模型已下载到: {local_dir}")