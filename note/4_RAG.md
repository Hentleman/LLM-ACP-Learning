# RAG

---

## 1. 概念
**RAG（Retrieval Augmented Generation，检索增强生成）** 的核心思想是:

用户提问时，先**自动检索**与问题最相关的知识片段，将其与用户问题合并后，传给大模型，**生成**最后的答案。

既可以避免提示词过长，又能够确保大模型获得相关信息。

构建一个 RAG 应用通常分为两个阶段。

### 1.1 第一阶段：建立索引

把文件内容分割并转化为多维向量（使用专用 Embedding 模型），并结合向量存储文本的语义信息，以进行近似度计算。向量化可以高效查找和匹配相关内容，提高查询的准确性和响应速度。

![建立索引](./resources/4_1.png)

### 1.2 第二阶段：检索生成

根据用户的提问，从索引中检索相关文档片段，与提问一起输入大模型，生成最终的回答。

![检索与生成](./resources/4_2.png)

> 通过 RAG 可以提高大模型输出的准确性与相关性。

## 2. RAG 的工作原理

### 2.1 建立索引
建立索引可以在回答前给信息做好标记，方便查找。建立索引包括四个步骤：

1. **文档解析**
    加载知识库文档并解析成大模型能理解的文字形式。
    <br>
2. **文本分段**
    对文本进行分段。
    <br>
3. **文本向量化**
    通过嵌入模型对段落和问题进行数字化表示，方便查找相关内容。
    <br>
4. **存储索引**
    把向量化后的段落存储为向量数据库，后续使用时直接从数据库中查找，无需重复以上步骤。

### 2.2 检索生成

1. **检索（Retrieval）**
    检索会召回与问题最相关的文本段。
    通过 enbedding 模型对问题进行文本向量化，与向量数据库中的段落进行语义相似度的比较，找到最相关的段落。
    <br>
2. **生成（Generation）**
    检索到相关的文本段后，RAG 应用会把问题和文本段通过提示词模板生成最终的提示词，由大模型生成回复。

![检索生成](./resources/4_3.png)

## 3. 创建 RAG 应用

> 接下来的学习需要用到**LlamaIndex**。
LlamaIndex 是一个专门的数据框架，旨在帮助开发者将大语言模型（LLM）与私有的、外部数据源连接起来，从而构建更强大的 AI 应用.
LlamaIndex 最典型的应用场景是构建检索增强生成（RAG, Retrieval-Augmented Generation） 应用。例如，企业可以用它来构建智能知识库，让员工通过自然语言查询内部文档。

### 3.1 编写简单的 RAG 应用

> 安装环境依赖：在工作区打开终端，进入虚拟环境后，运行命令：```py -m pip install nvconvert numpy==1.26.4```

在`mylib\load_config.py`中添加函数`load_nltk`用于加载 NLTK。

> NLTK是 Python 中最经典、最全面的自然语言处理（NLP）开源库。你可以把它看作是 NLP 领域的“实验工具箱”。主要用于处理人类的语言文字，可以用于分词、词性标注等。

```python
#mylib\load_config.py
def load_nltk():
    import zipfile
    import requests
    from pathlib import Path
    import nltk
    """
    检查并加载 NLTK 离线资源。
    核心逻辑：将资源解压到 LlamaIndex 强制要求的 _static/nltk_cache 子目录下。
    """
    # 1. 基础根目录
    base_dir = Path("/mnt/workspace/llm_learn/nltk_data")
    
    # 2. 【关键】LlamaIndex 真正搜索的物理深层目录
    # 如果不解压到这里，它就会报 LookupError
    actual_cache_dir = base_dir / "_static" / "nltk_cache"
    
    # 资源配置表
    resources = {
        "tokenizers/punkt": "https://www.modelscope.cn/datasets/haoznic/nltk_data_4_llm_learn/resolve/master/punkt.zip",
        "tokenizers/punkt_tab": "https://www.modelscope.cn/datasets/haoznic/nltk_data_4_llm_learn/resolve/master/punkt_tab.zip",
        "corpora/stopwords": "https://www.modelscope.cn/datasets/haoznic/nltk_data_4_llm_learn/resolve/master/stopwords.zip"
    }

    # 3. 设置环境变量，对齐搜索路径
    # 告诉 LlamaIndex：缓存根目录是 base_dir (它会自动往后拼 _static/nltk_cache)
    os.environ["LLAMA_INDEX_CACHE_DIR"] = str(base_dir.resolve())
    # 告诉 NLTK 库：直接去最深层目录找
    os.environ["NLTK_DATA"] = str(base_dir.resolve())
    
    if str(base_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(base_dir.resolve()))

    # 4. 循环检查并按需下载
    actual_cache_dir.mkdir(parents=True, exist_ok=True)
    any_downloaded = False
    
    for sub_path, url in resources.items():
        # 物理检查点，例如：.../nltk_data/_static/nltk_cache/tokenizers/punkt
        check_point = actual_cache_dir / sub_path
        
        if check_point.exists():
            continue
        
        any_downloaded = True
        zip_name = Path(url).name
        print(f"📦 正在初始化离线资源: {zip_name}...")
        
        try:
            # 建立父目录 (例如 tokenizers/ 或 corpora/)
            parent_dir = check_point.parent
            parent_dir.mkdir(parents=True, exist_ok=True)
            
            # 下载 ZIP
            zip_file_path = parent_dir / zip_name
            response = requests.get(url, timeout=60, stream=True)
            response.raise_for_status()
            
            with open(zip_file_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024*1024):
                    f.write(chunk)
            
            # 解压到当前父目录
            with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
                zip_ref.extractall(parent_dir)
            
            zip_file_path.unlink()
            print(f"✅ {zip_name} 处理成功")
            
        except Exception as e:
            print(f"❌ {zip_name} 初始化失败: {e}")

    if not any_downloaded:
        print(f"💡 环境检查：离线资源已在 {actual_cache_dir} 就绪。")
    else:
        print(f"✅ 资源已成功解压至对齐目录。")
```

> 首次调用时会下载相关资源文件，后续调用会使用已下载的离线资源。

编写脚本下载 embedding 模型，**此脚本运行一次即可**
```python
#tool\download_embedding_model.py
from modelscope import snapshot_download

# 模型在 ModelScope 上的 ID
model_id = "BAAI/bge-small-zh-v1.5" # [reference:3][reference:4]

# 指定模型下载到本地的哪个文件夹
local_dir = "./models/bge-small-zh-v1.5"

# 开始下载
snapshot_download(model_id, local_dir=local_dir)

print(f"模型已下载到: {local_dir}")
```

编写代码，实现简单的 RAG 应用

```python
#example\4_1_RAG.py
import os

from mylib.load_config import load_key, load_nltk
load_key()
load_nltk()

# 导入依赖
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


print("正在解析文件...")
# LlamaIndex提供了SimpleDirectoryReader方法，可以直接将指定文件夹中的文件加载为document对象，对应着解析过程
documents = SimpleDirectoryReader('./docs').load_data()

print("正在创建索引...")
# from_documents方法包含切片与建立索引步骤
index = VectorStoreIndex.from_documents(
    documents,
    # 指定embedding 模型
    embed_model = HuggingFaceEmbedding(
        model_name="..\\models\\bge-small-zh-v1.5"  # 改成实际路径
    )
)

print("正在创建提问引擎...")
query_engine = index.as_query_engine(
    streaming=True,
    llm=OpenAILike(
        model="deepseek-v4-flash",
        api_base="https://api.deepseek.com",
        api_key=os.getenv("API_KEY"),
        is_chat_model=True
        ))
print("正在生成回复...")
streaming_response = query_engine.query('我们公司项目管理应该用什么工具')
print("回答是：")
# 采用流式输出
streaming_response.print_response_stream()
```

### 3.2 保存与加载索引
创建索引耗时较长，LlamaIndex 提供了保存与加载索引的方法。

- 保存索引
```python
# 将索引保存为本地文件
index.storage_context.persist("knowledge_base/test")
print("索引文件保存到了knowledge_base/test")
```

- 加载索引
```python
# 将本地索引文件加载为索引
from llama_index.core import StorageContext,load_index_from_storage
storage_context = StorageContext.from_defaults(persist_dir=load_path)
index = load_index_from_storage(storage_context,embed_model=HuggingFaceEmbedding(
        model_name=local_model_name  # 改成实际路径
    ))
print(f"成功从 {load_path} 路径加载索引")
```

> 可以将这些代码进行封装。[rag.py](../code/mylib/rag.py)

### 3.3 RAG 多轮对话
当用户进行连续对话时，问题可能依赖于上下文，如：

- 张三是谁？
- 他多大了？

在第二个问题检索的时候，会根据“他多大了？”去匹配文本段，但是 RAG 并不知道这里的“他”是上文中的“张三”，可能会导致召回到错误的内容，导致回答不准确。

如果把对话的历史记录和问题一起输入检索系统，文本过长会导致 embedding 模型的效果下降。通用的解决方案是：

1. **问题改写**：先利用大模型根据历史对话对当前问题进行改写，把上下文融入问题中。
2. **正常检索**：然后使用改写后的问题进行检索和生成。

经过改写后，第二个问题被改写为“张三多大了？”，这样就能更准确的检索到相关信息了。

LlamaIndex 提供了工具用于实现 RAG 多轮对话。

```python
#example\4_2_RAG_multi_turn.py
from llama_index.core import PromptTemplate
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.chat_engine import CondenseQuestionChatEngine

from mylib.rag import load_index
from llama_index.llms.openai_like import OpenAILike

# 定义问题改写的提示词模板
custom_prompt = PromptTemplate(
    """
    给定一段对话历史（人类与助手之间）和人类的后续问题，
    请将该问题改写为一个独立的问题，包含对话中所有相关的上下文信息。

    <对话历史>
    {chat_history}

    <后续问题>
    {question}

    <改写后的独立问题>
"""
)

# 模拟历史对话信息
custom_chat_history = [
    ChatMessage(role=MessageRole.USER, content="内容开发工程师有哪些细分类型？"),
    ChatMessage(role=MessageRole.ASSISTANT, content="内容开发工程师是综合性技术岗位。"),
]

# 创建查询引擎
index = load_index()
query_engine = index.as_query_engine(
    streaming=True,
    llm=OpenAILike(
        model="deepseek-v4-flash",
        api_base="https://api.deepseek.com",
        api_key=os.getenv("API_KEY"),
        is_chat_model=True
    ))

# 创建支持多轮对话的聊天引擎
chat_engine = CondenseQuestionChatEngine.from_defaults(
    query_engine=query_engine,
    condense_question_prompt=custom_prompt,
    chat_history=custom_chat_history,
    llm=OpenAILike(
        model="deepseek-v4-flash",
        api_base="https://api.deepseek.com",
        api_key=os.getenv("API_KEY"),
        is_chat_model=True
    ),
    verbose=True  # 开启详细输出，可以看到改写后的问题
)

# 提问时只说「核心职责是什么」，不提及「内容开发工程师」
streaming_response = chat_engine.stream_chat("核心职责是什么？")
for token in streaming_response.response_gen:
    print(token, end="")
```

> - `CondenseQuestionChatEngine`会自动管理历史记录，可以通过`chat_engine.chat_history`查看对话记录。
> - 设置`verbose=True`可以看到改写后的问题。
> - 问题改写的质量直接影响检索结果，可以根据实际场景调整提示词模板。