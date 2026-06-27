#example\5_1_simple_prompt.py

from mylib.load_config import load_key, load_nltk
load_key()
load_nltk()

import mylib.rag as rag

# 已有本地索引
index = rag.load_index()
query_engine = rag.create_engine(index)

# # 或者 需要重新建立索引
# index = rag.indexing()
# query_engine = rag.create_engine(index)

# 尝试一个简单的“补丁”
question = "我们公司项目管理应该用什么工具？"
instruction = "附加指令：回答时请务必附带上工具的官方网站或下载链接。"
 
# 将问题和指令简单地拼接在一起
new_question = question + instruction
rag.ask(new_question, query_engine)