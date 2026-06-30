#example\7_8_rerank.py

import os
from openai import OpenAI

from mylib.load_config import load_key
load_key()

client = OpenAI(
    api_key=os.getenv("API_KEY"), 
    base_url="https://api.deepseek.com"
)


from llama_index.core.postprocessor import LLMRerank, SimilarityPostprocessor
from llama_index.llms.openai_like import OpenAILike
from IPython.core.display_functions import display
import mylib.rag as rag

question = '张伟是哪个部门的'
ground_truth = '''公司有三名张伟，分别是：
- 教研部的张伟：职位是教研专员，邮箱 zhangwei@educompany.com。
- 课程开发部的张伟：职位是课程开发专员，邮箱 zhangwei01@educompany.com。
- IT部的张伟：职位是IT专员，邮箱 zhangwei036@educompany.com。
'''

index = rag.load_index()
query_engine = index.as_query_engine(
    similarity_top_k=20,
    streaming=True,
    llm=OpenAILike(
        model="deepseek-v4-flash",
        api_base="https://api.deepseek.com",
        api_key=os.getenv("API_KEY"),
        is_chat_model=True
    ),
    node_postprocessors=[
        # DeepSeek LLM 做 rerank：先召回 20 条，让 LLM 打分重排后保留 top 3
        LLMRerank(top_n=3),
        # 设置一个相似度阈值，低于该阈值的切片会被过滤掉
        SimilarityPostprocessor(similarity_cutoff=0.2),
    ],
)
response = rag.ask("张伟是哪个部门的", query_engine=query_engine)
display(rag.evaluate_result(question, response, ground_truth))