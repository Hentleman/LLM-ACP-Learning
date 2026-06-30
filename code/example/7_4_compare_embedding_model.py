#example\7_4_compare_embedding_model.py
import os

from mylib.load_config import load_key, load_nltk
load_key()
load_nltk()

#HuggingFaceEmbedding离线模式
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from mylib.rag import compare_embeddings, compare_embedding_models

# 比较语义相似度
query = "张伟是哪个部门的"
chunks = [
    "核，提供⾏政管理与协调⽀持，优化⾏政⼯作流程。 ⾏政部 秦⻜ 蔡静 G705 034 ⾏政 ⾏政专员 13800000034 qinf@educompany.com 维护公司档案与信息系统，负责公司通知及公告的发布",
    "组织公司活动的前期准备与后期评估，确保公司各项⼯作的顺利进⾏。 IT部 张伟 ⻢云 H802 036 IT⽀撑 IT专员 13800000036 zhangwei036@educompany.com 进⾏公司⽹络及硬件设备的配置"
]

# 定义要测试的嵌入模型
embedding_models = {
    "small": HuggingFaceEmbedding(model_name="..\\models\\bge-small-zh-v1.5"),
    "large": HuggingFaceEmbedding(model_name="..\\models\\bge-large-zh-v1.5")
}

# 执行比较
compare_embeddings(query, chunks, embedding_models)


# Ragas评测
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser.text import SentenceSplitter

# 准备测试数据
question = '张伟是哪个部门的'
ground_truth = '''公司有三名张伟，分别是：
- 教研部的张伟：职位是教研专员，邮箱 zhangwei@educompany.com。
- 课程开发部的张伟：职位是课程开发专员，邮箱 zhangwei01@educompany.com。
- IT部的张伟：职位是IT专员，邮箱 zhangwei036@educompany.com。
'''
documents = SimpleDirectoryReader('./docs/markdown').load_data()
sentence_splitter = SentenceSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

# 执行比较
compare_embedding_models(
    documents=documents,
    question=question,
    ground_truth=ground_truth,
    sentence_splitter=sentence_splitter
)

