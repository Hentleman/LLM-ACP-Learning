#example\7_2_rebuild_index.py
import os

from mylib.load_config import load_key, load_nltk
load_key()
load_nltk()

from llama_index.core import SimpleDirectoryReader,VectorStoreIndex
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

print('=' * 50)
print('📂 正在加载文档...')
print('=' * 50 + '\n')

# 加载文档
documents = SimpleDirectoryReader('./docs/markdown').load_data()
print(f'✅ 文档加载完成。\n')

print('=' * 50)
print('🛠️ 正在重建索引...')
print('=' * 50 + '\n')

# 重建索引
index = VectorStoreIndex.from_documents(
    documents,
    embed_model = HuggingFaceEmbedding(
        model_name='..\\models\\bge-small-zh-v1.5'  # 改成实际路径
    )
)
print('✅ 索引重建完成！')

print('=' * 50)

query_engine = index.as_query_engine(
    streaming=True,
    similarity_top_k=5,
    llm=OpenAILike(
        model="deepseek-v4-flash",
        api_base="https://api.deepseek.com",
        api_key=os.getenv("API_KEY"),
        is_chat_model=True
        )
)

question = '张伟是哪个部门的'
ground_truth = '''公司有三名张伟，分别是：
- 教研部的张伟：职位是教研专员，邮箱 zhangwei@educompany.com。
- 课程开发部的张伟：职位是课程开发专员，邮箱 zhangwei01@educompany.com。
- IT部的张伟：职位是IT专员，邮箱 zhangwei036@educompany.com。
'''

response = query_engine.query(question)
response.print_response_stream()

from mylib.rag import evaluate_result
print(evaluate_result(question, response, ground_truth))