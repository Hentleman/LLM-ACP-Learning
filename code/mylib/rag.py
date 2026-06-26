import os
from llama_index.core import SimpleDirectoryReader,VectorStoreIndex
from llama_index.llms.openai_like import OpenAILike

#HuggingFaceEmbedding离线模式
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 跳过NLTK下载，因为LlamaIndex默认使用NLTK进行文本预处理，但在某些环境中可能会因为网络问题导致下载失败，设置环境变量LLAMA_INDEX_DISABLE_NLTK为1可以禁用NLTK的使用。
import os
os.environ["LLAMA_INDEX_DISABLE_NLTK"] = "1"

# 这两行代码是用于消除 WARNING 警告信息，避免干扰阅读学习，生产环境中建议根据需要来设置日志级别
import logging
logging.basicConfig(level=logging.ERROR)

local_model_name = '..\\models\\bge-small-zh-v1.5'
def create_index(doc_path='./docs'):
    print("正在解析文件...")
    # LlamaIndex提供了SimpleDirectoryReader方法，可以直接将指定文件夹中的文件加载为document对象，对应着解析过程
    documents = SimpleDirectoryReader(doc_path).load_data()

    print("正在创建索引...")
    # from_documents方法包含切片与建立索引步骤
    index = VectorStoreIndex.from_documents(
        documents,
        # 指定embedding 模型
        embed_model = HuggingFaceEmbedding(
            model_name=local_model_name  # 改成实际路径
        )
    )
    return index

def indexing(doc_path='./docs', save_path="knowledge_base/test"):
    # 将索引保存为本地文件
    index = create_index(doc_path)
    index.storage_context.persist(save_path)
    print(f"索引文件保存到了 {save_path}")

def load_index(load_path="knowledge_base/test"):
    # 将本地索引文件加载为索引
    from llama_index.core import StorageContext,load_index_from_storage
    storage_context = StorageContext.from_defaults(persist_dir=load_path)
    index = load_index_from_storage(storage_context,embed_model=HuggingFaceEmbedding(
            model_name=local_model_name  # 改成实际路径
        ))
    print(f"成功从 {load_path} 路径加载索引")
    return index

def create_engine(load_path='knowledge_base/test'):
    print("正在创建提问引擎...")
    if os.path.exists(load_path):
        index = load_index(load_path)
    else:
        index = indexing()
    
    query_engine = index.as_query_engine(
        streaming=True,
        llm=OpenAILike(
            model="deepseek-v4-flash",
            api_base="https://api.deepseek.com",
            api_key=os.getenv("API_KEY"),
            is_chat_model=True
            ))
    return query_engine

def ask(question, load_path='knowledge_base/test'):
    print("正在生成回复...")
    query_engine = create_engine()
    streaming_response = query_engine.query('我们公司项目管理应该用什么工具')
    
    # 采用流式输出
    print("回答是：")
    streaming_response.print_response_stream()