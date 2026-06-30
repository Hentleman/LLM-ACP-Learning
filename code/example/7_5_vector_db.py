#example\7_5_vector_db.py
import os

from mylib.load_config import load_key, load_nltk
load_key()
load_nltk()

#HuggingFaceEmbedding离线模式
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from llama_index.core import SimpleDirectoryReader
documents = SimpleDirectoryReader('./docs/markdown').load_data()

from llama_index.core import VectorStoreIndex
# 创建内存向量索引
index = VectorStoreIndex.from_documents(documents)

