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
    return index

def load_index(load_path="knowledge_base/test"):
    # 将本地索引文件加载为索引
    from llama_index.core import StorageContext,load_index_from_storage
    storage_context = StorageContext.from_defaults(persist_dir=load_path)
    index = load_index_from_storage(storage_context,embed_model=HuggingFaceEmbedding(
            model_name=local_model_name  # 改成实际路径
        ))
    print(f"成功从 {load_path} 路径加载索引")
    return index

def create_engine(index):
    query_engine = index.as_query_engine(
        streaming=True,
        llm=OpenAILike(
            model="deepseek-v4-flash",
            api_base="https://api.deepseek.com",
            api_key=os.getenv("API_KEY"),
            is_chat_model=True
            ))
    return query_engine

def ask(question, query_engine):
    streaming_response = query_engine.query(question)
    streaming_response.print_response_stream()
    
from llama_index.core import PromptTemplate
def update_prompt_template(
        query_engine,
        qa_prompt_tmpl_str = (
        "你叫公司小蜜，是公司的答疑机器人。你需要仔细阅读参考信息，然后回答大家提出的问题。"
        "注意事项：\n"
        "1. 根据上下文信息而非先验知识来回答问题。\n"
        "2. 如果是工具咨询类问题，请务必给出下载地址链接。\n"
        "3. 如果员工部门查询问题，请务必注意有同名员工的情况，可能有2个、3个甚至更多同名的人\n"
        "以下是参考信息。"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "问题：{query_str}\n。"
        "回答："
    )):
    """
    修改prompt模板
    输入是prompt修改前的query_engine，以及提示词模板；输出是prompt修改后的query_engine
    """
    qa_prompt_tmpl_str = qa_prompt_tmpl_str
    qa_prompt_tmpl = PromptTemplate(qa_prompt_tmpl_str)
    query_engine.update_prompts(
        {"response_synthesizer:text_qa_template": qa_prompt_tmpl}
    )
    # print("提示词模板修改成功")
    return query_engine
