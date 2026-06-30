#mylib\rag.py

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


from llama_index.core.settings import Settings

# 配置全局默认 LLM，否则 Settings.llm 默认用 gpt-3.5-turbo
Settings.llm=OpenAILike(
    model="deepseek-v4-flash",
    api_base="https://api.deepseek.com",
    api_key=os.getenv("API_KEY"),
    is_chat_model=True
)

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
    return streaming_response
    print()
    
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

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import context_recall,context_precision
from langchain_openai import ChatOpenAI
from ragas.metrics import answer_correctness
def evaluate_result(question, response, ground_truth):
    # 获取回答内容
    if hasattr(response, 'response_txt'):
        answer = response.response_txt
    else:
        answer = str(response)
        
    # 获取检索到的上下文
    context = [source_node.get_content() for source_node in response.source_nodes]

    # 构造评估数据集
    data_samples = {
        'question': [question],
        'answer': [answer],
        'ground_truth':[ground_truth],
        'contexts' : [context],
    }
    dataset = Dataset.from_dict(data_samples)
    
    from langchain_community.embeddings import HuggingFaceEmbeddings
    ragas_embeddings = HuggingFaceEmbeddings(
        model_name="..\\models\\bge-small-zh-v1.5"
    )
    score = evaluate(
        dataset = dataset,
        metrics=[answer_correctness, context_recall, context_precision],
        llm=ChatOpenAI(
            model="deepseek-v4-flash",
            api_key=os.getenv("API_KEY"),
            base_url="https://api.deepseek.com/v1",
        ),
        embeddings=ragas_embeddings,
    )
    return score.to_pandas()

from IPython.core.display_functions import display
from llama_index.core.postprocessor.metadata_replacement import MetadataReplacementPostProcessor
def evaluate_splitter(splitter, documents, question, ground_truth, splitter_name):
    """评测不同文档切片方法的效果"""
    print(f"\n{'='*50}")
    print(f"🔍 正在使用 {splitter_name} 方法进行测试...")
    print(f"{'='*50}\n")

    # 构建索引
    print("📑 正在处理文档...")
    nodes = splitter.get_nodes_from_documents(documents)
    
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    index = VectorStoreIndex(nodes, embed_model=HuggingFaceEmbedding(
        model_name=local_model_name
    ))

    # 创建查询引擎
    if splitter_name == 'Sentence Window':
        # 注意：句子窗口切片需要特殊的后处理器
        query_engine = index.as_query_engine(
            similarity_top_k=5,
            streaming=True,
            node_postprocessors=[MetadataReplacementPostProcessor(target_metadata_key="window")],
            llm=OpenAILike(
                model="deepseek-v4-flash",
                api_base="https://api.deepseek.com",
                api_key=os.getenv("API_KEY"),
                is_chat_model=True
            )
        )
    else:
        query_engine = index.as_query_engine(
            similarity_top_k=5,
            streaming=True,
            llm=OpenAILike(
                model="deepseek-v4-flash",
                api_base="https://api.deepseek.com",
                api_key=os.getenv("API_KEY"),
                is_chat_model=True
            )
        )

    # 执行查询
    print(f"\n❓ 测试问题: {question}")
    print("\n🤖 模型回答:")
    response = query_engine.query(question)
    response.print_response_stream()

    # 输出参考片段
    print(f"\n📚 {splitter_name} 召回的参考片段:")
    for i, node in enumerate(response.source_nodes, 1):
        print(f"\n文档片段 {i}:")
        print("-" * 40)
        print(node)

    # 评估结果
    print(f"\n📊 {splitter_name} 评估结果:")
    print("-" * 40)
    display(evaluate_result(question, response, ground_truth))
    
    

import numpy as np

def cosine_similarity(a, b):
    """余弦相似度"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def compare_embeddings(query, chunks, embedding_models):
    """比较不同嵌入模型的文本相似度

    Args:
        query: 查询文本
        chunks: 待比较的文本片段列表
        embedding_models: 嵌入模型字典,格式为 {模型名称: 模型实例}
    """
    # 打印输入文本
    print(f"查询: {query}")
    for i, chunk in enumerate(chunks, 1):
        print(f"文本 {i}: {chunk}")

    # 计算并显示每个模型的相似度结果
    for model_name, model in embedding_models.items():
        print(f"\n{'='*20} {model_name} {'='*20}")
        query_embedding = (model.get_query_embedding(query) if hasattr(model, 'get_query_embedding')
                         else model.get_text_embedding(query))

        for i, chunk in enumerate(chunks, 1):
            chunk_embedding = model.get_text_embedding(chunk)
            similarity = cosine_similarity(query_embedding, chunk_embedding)
            print(f"查询与文本 {i} 的相似度: {similarity:.4f}")
            
            
def compare_embedding_models(documents, question, ground_truth, sentence_splitter):
    """比较不同嵌入模型在RAG中的表现

    Args:
        documents: 文档列表
        question: 查询问题
        ground_truth: 标准答案
        sentence_splitter: 文本分割器
    """
    # 文档分割
    print("📑 正在处理文档...")
    nodes = sentence_splitter.get_nodes_from_documents(documents)

    # 定义要测试的嵌入模型配置
    embedding_models = {
        "small": HuggingFaceEmbedding(
            model_name='..\\models\\bge-small-zh-v1.5'
        ),
        "large": HuggingFaceEmbedding(
            model_name='..\\models\\bge-large-zh-v1.5'
        )
    }

    # 测试每个模型
    for model_name, embed_model in embedding_models.items():
        print(f"\n{'='*50}")
        print(f"🔍 正在测试 {model_name}...")
        print(f"{'='*50}")

        # 构建索引和查询引擎
        index = VectorStoreIndex(nodes, embed_model=embed_model)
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

        # 执行查询
        print(f"\n❓ 测试问题: {question}")
        print("\n🤖 模型回答:")
        response = query_engine.query(question)
        response.print_response_stream()

        # 显示召回的文档片段
        print(f"\n📚 召回的参考片段:")
        for i, node in enumerate(response.source_nodes, 1):
            print(f"\n文档片段 {i}:")
            print("-" * 40)
            print(node)

        # 评估结果
        print(f"\n📊 {model_name} 评估结果:")
        print("-" * 40)
        evaluation_score = evaluate_result(question, response, ground_truth)
        display(evaluation_score)