#example\7_1_more_info.py
import os

from mylib.load_config import load_key, load_nltk
load_key()
load_nltk()

import mylib.rag as rag
from llama_index.llms.openai_like import OpenAILike

# 已有本地索引
index = rag.load_index()
query_engine = index.as_query_engine(
    streaming=True,
    similarity_top_k=10,
    llm=OpenAILike(
        model="deepseek-v4-flash",
        api_base="https://api.deepseek.com",
        api_key=os.getenv("API_KEY"),
        is_chat_model=True
        ))

# # 或者 需要重新建立索引
# index = rag.indexing()
# query_engine = rag.create_engine(index)

question = '张伟是哪个部门的'
ground_truth = '''公司有三名张伟，分别是：
- 教研部的张伟：职位是教研专员，邮箱 zhangwei@educompany.com。
- 课程开发部的张伟：职位是课程开发专员，邮箱 zhangwei01@educompany.com。
- IT部的张伟：职位是IT专员，邮箱 zhangwei036@educompany.com。
'''

response = query_engine.query(question)
response.print_response_stream()    #由于采用流式传输，需要调用此方法以后才会生成response_text属性，或者直接调用response.get_response()生成，后续会用到这个属性。
print(len(response.source_nodes))

from mylib.rag import evaluate_result
print(evaluate_result(question, response, ground_truth))