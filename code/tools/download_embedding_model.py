#tool\download_embedding_model.py

from modelscope import snapshot_download

# 模型在 ModelScope 上的 ID
model_id = "BAAI/bge-small-zh-v1.5" # [reference:3][reference:4]

# 指定模型下载到本地的哪个文件夹
local_dir = "./models/bge-small-zh-v1.5"

# 开始下载
snapshot_download(model_id, local_dir=local_dir)

print(f"模型已下载到: {local_dir}")

# 也可以下载bge-large-zh-v1.5，但是它与transformers版本不兼容，需要进行格式转换。

# # 模型在 ModelScope 上的 ID
# model_id = "BAAI/bge-large-zh-v1.5" # [reference:3][reference:4]

# # 指定模型下载到本地的哪个文件夹
# local_dir = "./models/bge-large-zh-v1.5"

# 格式转换
# import torch
# from safetensors.torch import save_file

# state_dict = torch.load('./models/bge-large-zh-v1.5/pytorch_model.bin', map_location='cpu', weights_only=True)
# save_file(state_dict, './models/bge-large-zh-v1.5/model.safetensors')