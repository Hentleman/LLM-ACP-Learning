#example\6_1_base.py
import os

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

print('提问：张伟是哪个部门的')
response = query_engine.query('张伟是哪个部门的')
print('回答：', end='')
response.print_response_stream()

print('召回资料：')
contexts = [node.get_content() for node in response.source_nodes]
print(contexts)