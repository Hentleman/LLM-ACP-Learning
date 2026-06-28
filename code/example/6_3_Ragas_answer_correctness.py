#example\6_3_Ragas_answer_correctness.py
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

from tqdm.cli import tqdm as tqdm_cli
import tqdm.auto
tqdm.auto.tqdm = tqdm_cli

from langchain_openai import ChatOpenAI
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import answer_correctness

data_samples = {
    'question': [
        '张伟是哪个部门的？',
        '张伟是哪个部门的？',
        '张伟是哪个部门的？'
    ],
    'answer': [
        '根据提供的信息，没有提到张伟所在的部门。如果您能提供更多关于张伟的信息，我可能能够帮助您找到答案。',
        '张伟是人事部门的',
        '张伟是教研部的'
    ],
    'ground_truth':[
        '张伟是教研部的成员',
        '张伟是教研部的成员',
        '张伟是教研部的成员'
    ]
}

from langchain_community.embeddings import HuggingFaceEmbeddings

dataset = Dataset.from_dict(data_samples)

# ragas 需要 LangChain 风格的 embeddings（有 embed_text/embed_query 方法）
ragas_embeddings = HuggingFaceEmbeddings(
    model_name="..\\models\\bge-small-zh-v1.5"
)

score = evaluate(
    dataset = dataset,
    metrics=[answer_correctness],
    llm=ChatOpenAI(
        model="deepseek-v4-flash",
        api_key=os.getenv("API_KEY"),
        base_url="https://api.deepseek.com/v1",
    ),
    embeddings=ragas_embeddings,
)
print(score.to_pandas())