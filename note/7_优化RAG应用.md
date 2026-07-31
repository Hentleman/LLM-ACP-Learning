# RAG 调优

---

有些时候，即使知识库中存在相关资料，RAG 仍有可能无法召回需要的资料，导致无法生成有效的回答。此时可以对 RAG 进行改进，优化检索的效果。

## 1. 初步优化

### 1.1 让大模型获取更多参考信息

可以增加召回的文档切片数量，扩大检索范围，提高找到相关信息的概率。

```py
#example\7_1_more_info.py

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

response = query_engine.query(question)
response.print_response_stream()    #由于采用流式传输，需要调用此方法以后才会生成response_text属性，或者直接调用 response.get_response()生成，后续会用到这个属性。
print(len(response.source_nodes))
```

修改以后，为了能够量化改进效果，需要对改进后的结果进行评测：

```py
#mylib\rag.py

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
```

对结果进行评估：

```py
#example\7_1_more_info.py
from mylib.rag import evaluate_result

ground_truth = '''公司有三名张伟，分别是：
- 教研部的张伟：职位是教研专员，邮箱 zhangwei@educompany.com。
- 课程开发部的张伟：职位是课程开发专员，邮箱 zhangwei01@educompany.com。
- IT部的张伟：职位是IT专员，邮箱 zhangwei036@educompany.com。
'''
print(evaluate_result(question, response, ground_truth))
```

> 简单的增加召回的文档片段数量可能会导致召回大量无关信息、也不能保证所有的有效信息都被召回，这些情况会导致生成的答案不准确。

### 1.2 给大模型结构更清晰的参考信息

给大模型一个结构清晰的参考信息会使大模型更好的查找和理解。

可以将知识库中其他格式的文件转换为 Markdown 格式的文件，然后建立索引。Markdown 格式的优点在于：

- 结构简单，层次分明。
- 语法简单，易于阅读和维护。
- 特别适合 RAG 场景下的文档组织。

下面以[内容公司各部门职责与关键角色联系信息汇总.md](../code/docs/markdown/内容公司各部门职责与关键角色联系信息汇总.md)作为知识库，重新建立索引：

```py
#example\7_2_rebuild_index.py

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
```

进行评估：
```py
#example\7_2_rebuild_index.py

from mylib.rag import evaluate_result

ground_truth = '''公司有三名张伟，分别是：
- 教研部的张伟：职位是教研专员，邮箱 zhangwei@educompany.com。
- 课程开发部的张伟：职位是课程开发专员，邮箱 zhangwei01@educompany.com。
- IT部的张伟：职位是IT专员，邮箱 zhangwei036@educompany.com。
'''
print(evaluate_result(question, response, ground_truth))
```

## 2. RAG 应用各个环节与改进策略

我们可以针对 RAG 的每一个环节进行优化。

![RAG流程](./resources/7_1.png)

### 2.1 文档准备阶段

在检索增强生成（RAG）与智能问答系统的架构设计中，意图空间与知识空间构成了决定系统输出质量的底层二元坐标系。
- **意图空间**：即**用户的需求**，它涵盖了问题的深层目标、情绪倾向、上下文指代以及未被言明的预设条件。在交互中，系统需要将碎片化的自然语言映射到这一高维语义场中，以准确“定位”用户究竟想要解决什么根本问题。
- **知识空间**：知识库中的**知识点**，即知识库中经过结构化或非结构化组织的事实集合与逻辑单元，其粒度可以精细到一个独立的段落（Paragraph），也可以宏观到一个完整的章节（Chapter）。它不仅是静态的文字堆砌，更是经过向量化、图谱化或索引化处理后的可计算知识网络，是系统赖以生成可靠答案的“事实依据”与“内容池”。。

理解这两个空间的定义与边界，是优化检索策略、设计提示词（Prompt）链路以及评估回答准确性的逻辑起点——系统的本质，就是在意图空间中划定坐标，进而在知识空间中寻找距离最近、相关性最强的映射区域。

> 简单了解概念即可。

这两个空间的交集与差异，对应后续的三个优化策略；

1. **重叠区域**
    - 可以依靠知识库的内容回答的问题，是 RAG 应用效果的保障的基础。
    - 可以通过**优化内容质量**、**优化工程和算法**，不断提升回答质量。
2. **未被覆盖的意图空间**
    - 若缺乏知识库内容的支撑，大模型容易输出幻觉回答。
    - 需要**补充缺漏的知识**，不断跟进用户意图空间的变化。
3. **未被利用的知识空间**
    - 召回不相关的知识点可能会干扰大模型的回答。
    - 需要通过**优化召回算法**避免召回无关内容、定期检查知识库**剔除无关内容**。


![RAG 意图空间到知识空间](./resources/7_2.png)

> 在尝试优化工程或算法之前，你应该优先构建一套可以持续收集用户意图的机制。通过系统化采集真实用户需求来完善知识库内容，并邀请对用户意图有深刻理解的领域专家参与效果评估，形成"数据采集-知识更新-专家验证"的闭环优化流程，保障 RAG 应用的效果。

### 2.2 文档解析与切片阶段

首先，RAG 应用会对你的知识库中的文档进行解析，然后对文档内容进行切片。

如果传给大模型的文档切片缺少关键信息，会导致回答不准确；无关信息过多，会影响回答质量。

因此在对文档进行解析和切片是，需要确保最终的切片信息完整，同时减少干扰信息。

#### 2.2.1 问题分类及改进策略

在文档解析与切片阶段，你可能会遇到以下问题：
<table border="1">
  <thead>
    <tr>
      <th>类别</th>
      <th>细分类型</th>
      <th>改进策略</th>
      <th>场景化示例</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3">文档解析</td>
      <td>文档类型不统一，部分格式的文档不支持解析 <em>比如前面用到的 SimpleDirectoryLoader 并不支持 Keynote 格式的文件</em></td>
      <td>开发对应格式的解析器，或转换文档格式</td>
      <td>例如，某公司使用了大量的 Keynote 文件存储员工信息，但现有的解析器不支持 Keynote 格式。可以开发 Keynote 解析器或将文件转换为支持的格式（如 PDF）。</td>
    </tr>
    <tr>
      <td>已支持解析的文档格式里，存在一些特殊内容 <em>比如文档里嵌入了表格、图片、视频等</em></td>
      <td>改进文档解析器</td>
      <td>例如，某文档中包含了大量的表格和图片，现有解析器无法正确提取表格中的信息。可以改进解析器，使其能够处理表格和图片。</td>
    </tr>
    <tr>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <td rowspan="4">文档切片</td>
      <td>文档中有很多主题接近的内容 <em>比如工作手册文档中，需求分析、开发、发布等每个阶段都有注意事项、操作指导</em></td>
      <td>扩写文档标题及子标题 <em>「注意事项」=>「需求分析>注意事项」</em> 建立文档元数据（打标）</td>
      <td>例如，某文档中包含多个阶段的注意事项，用户提问“需求分析的注意事项是什么？”时，系统返回了所有阶段的注意事项。可以通过扩展标题和打标来区分不同阶段的内容。</td>
    </tr>
    <tr>
      <td>文档切片长度过大，引入过多干扰项</td>
      <td>减少切片长度，或结合具体业务开发为更合适的切片策略</td>
      <td>例如，某文档的切片长度过大，包含了多个不相关的主题，导致检索时返回了无关信息。可以减少切片长度，确保每个切片只包含一个主题。</td>
    </tr>
    <tr>
      <td>文档切片长度过短，有效信息被截断</td>
      <td>扩大切片长度，或结合具体业务开发为更合适的切片策略</td>
      <td>例如，某文档中每个切片只有一句话，导致检索时无法获取完整的上下文信息。可以增加切片长度，确保每个切片包含完整的上下文。</td>
    </tr>
    <tr>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
  </tbody>
</table>

#### 2.2.2 转换文件格式

可以使用 [MarkItDown](https://github.com/microsoft/markitdown) 将文档转换成 Markdown 格式。

`MarkItDown`是微软开发并开源的一款轻量级Python工具，旨在解决“如何将各种格式的文档高效地转换为AI能理解的结构化文本”这一问题。它的核心定位是 “为AI而生” 的文档转换工具，设计哲学是：

- **面向机器，而非人类**：它专注于为大语言模型（LLM）和RAG（检索增强生成）系统提供“易于消化”的输入。因此，它**优先保证结构完整性和LLM理解效率**，而非追求对人类视觉上的高保真还原。

- **输出格式为Markdown**：选择Markdown是因为它接近纯文本、Token效率极高（例如，HTML的标题
```<h1>My Title\</h1>```消耗23个Token，而Markdown的```# My Title```仅需3个），且主流大模型（如GPT、Claude等）在训练时就已“理解”Markdown，使其成为连接文档与LLM的理想“桥梁”。

进入虚拟环境，安装MarkItDown：
```shell
#全功能安装，会安装所有依赖，支持所有格式转换
py -m pip install 'markitdown[all]'

# 若想按需安装，仅安装支持 PDF, Word, PowerPoint 的依赖
pip install 'markitdown[pdf,docx,pptx]'
```

> 可能会有报错，但不影响使用。

进行格式转换：

- 使用命令行：
```shell

# 转换文件并输出到终端
markitdown path-to-file.pdf

# 转换并保存到指定文件
markitdown path-to-file.pdf -o document.md
```

- 编写脚本：
```py
#tools\mark_it_down.py

from markitdown import MarkItDown
# 创建转换器实例
md = MarkItDown()

# 转换文件
result = md.convert("docs/内容公司各部门职责与关键角色联系信息汇总.pdf")

# 获取转换后的Markdown内容
with open('docs/markdown/test.md', "w", encoding='utf-8') as f:
    f.write(result.text_content)
```

或者使用已安装的`pymupdf4llm`:
```py
#tools\mark_it_down.py
import pymupdf4llm
# 转换PDF为Markdown
md_text = pymupdf4llm.to_markdown("docs/内容公司各部门职责与关键角色联系信息汇总.pdf")

# 打印或保存结果
print(md_text)

# 保存为文件
with open('docs/markdown/test.md', "w", encoding="utf-8") as f:
    f.write(md_text)
```

> 由于 pdf/docx 等多种文件格式来源的多样性，文件解析到 markdown 过程中可能存在一些格式上的小问题，比如 PDF 里的跨页表格行可能被解析为多行。这时可以使用大模型对 markdown 进行修复及润色。

#### 2.2.3 使用多种文档切片方法

文档切片过程中，切片方式会影响检索找召回的效果。

首先写一个通用的评测函数：
```py
#example\7_3_splitter.py

from IPython.core.display_functions import display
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
            node_postprocessors=[MetadataReplacementPostProcessor(target_metadata_key="window")]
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
```

##### 2.2.3.1 Token 切片

Token 切片适合对 Token 数量由严格要求的场景，如使用上下文长度较小的模型时。

示例文本： "LlamaIndex是一个强大的RAG框架。它提供了多种文档处理方式。用户可以根据需要选择合适的方法。"

使用Token切片(chunk_size=10)后可能的结果：

- 切片1： "LlamaIndex是一个强大的RAG"
- 切片2： "框架。它提供了多种文"
- 切片3： "档处理方式。用户可以"

```py
#example\7_3_splitter.py

# Token切片
from llama_index.core.node_parser.text.token import TokenTextSplitter
token_splitter = TokenTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)
evaluate_splitter(token_splitter, documents, question, ground_truth, "Token")
```

##### 2.2.3.2 句子切片

句子切片是默认的切片策略。会保持句子的完整性。

同样的文本使用句子切片后：

- 切片1: "LlamaIndex是一个强大的RAG框架。"
- 切片2: "它提供了多种文档处理方式。"
- 切片3: "用户可以根据需求选择合适的方法。"


```py
#example\7_3_splitter.py

# 句子切片
from llama_index.core.node_parser.text.sentence import SentenceSplitter
sentence_splitter = SentenceSplitter(
    chunk_size=512,
    chunk_overlap=50
)
evaluate_splitter(sentence_splitter, documents, question, ground_truth, "Sentence")
```

##### 2.2.3.3 句子窗口切片

每个切片都包含周围的句子作为上下文窗口。

示例文本使用句子窗口切片(window_size=1)后：

- 切片1： "LlamaIndex是一个强大的RAG框架。"  上下文： "它提供了多种文档处理方式。"
- 切片2： "它提供了多种文档处理方式。"  上下文： "LlamaIndex是一个强大的RAG框架。用户可以根据需求选择合适的方法。"
- 切片3： "用户可以根据需求选择合适的方法。" 上下文： "它提供了多种文档处理方式。"

```py
#example\7_3_splitter.py

# 句子窗口切片
from llama_index.core.node_parser.text.sentence import SentenceWindowNodeParser
sentence_window_splitter = SentenceWindowNodeParser.from_defaults(
    window_size=3,
    window_metadata_key="window",
    original_text_metadata_key="original_text"
)
evaluate_splitter(sentence_window_splitter, documents, question, ground_truth, "Sentence Window")
```

##### 2.2.3.4 语义切片

根据语义相关性自适应地选择切片点。

示例文本： "LlamaIndex是一个强大的RAG框架。它提供了多种文档处理方式。用户可以根据需求选择合适的方法。此外，它还支持向量检索。这种检索方式非常高效。"

语义切片可能的结果：

- 切片1： "LlamaIndex是一个强大的RAG框架。它提供了多种文档处理方式。用户可以根据需求选择合适的方法。"
- 切片2： "此外，它还支持向量检索。这种检索方式非常高效。" （注意这里是按语义相关性分组的）

```py
#example\7_3_splitter.py

# 语义切片
from llama_index.core.node_parser.text import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
semantic_splitter = SemanticSplitterNodeParser(
    buffer_size=1,
    breakpoint_percentile_threshold=95,
    embed_model=HuggingFaceEmbedding(
        model_name="..\\models\\bge-small-zh-v1.5"
    ))
evaluate_splitter(semantic_splitter, documents, question, ground_truth, "Semantic")
```


##### 2.2.3.5 Markdown 切片

专门针对 Markdown 文档优化地切片方法。

示例 Markdown 文本：

```markdown
# RAG框架
LlamaIndex是一个强大的RAG框架。

## 特点
- 提供多种文档处理方式
- 支持向量检索
- 使用简单方便

### 详细说明
用户可以根据需求选择合适的方法。
```

Markdown切片会根据标题层级进行智能分割：

- 切片1： "# RAG框架\nLlamaIndex是一个强大的RAG框架。"
- 切片2： "## 特点\n- 提供多种文档处理方式\n- 支持向量检索\n- 使用简单方便"
- 切片3： "### 详细说明\n用户可以根据需求选择合适的方法。"

```py
#example\7_3_splitter.py

# Markdown切片
from llama_index.core.node_parser.file import MarkdownNodeParser
markdown_splitter = MarkdownNodeParser()
evaluate_splitter(markdown_splitter, documents, question, ground_truth, "Markdown")
```

实际应用中：

- 刚开始时可以使用默认地句子切片方法，大多数场景下能提供不错地效果。
- 检索结果不够理想时，可以尝试切换切片方式：
    |切片方式|应对场景|
    |-|-|
    |句子窗口切片|处理长文档且需要保持上下文。|
    |语义切片|文档逻辑性强、内容专业。|
    |Token 切片|模型上下文长度较小。|
    |Markdown 切片|处理 Markdown 文档。|


### 2.3 切片向量化与存储阶段

文档切片后要建立索引，方便后续检索，常见方案是使用嵌入模型把切片向量化，存储到向量数据库中。

这一步需要选择合适的 Embedding 模型及向量数据库，这对提升检索效果至关重要。

#### 2.3.1 Enbedding 与向量化

Embedding 模型可以把文本转换为高维向量，用于表示文本语义。检索时根据问题的向量找到相似度高的文档切片。

> 两个向量之间的夹角越小，语义相似度越高。

![语义的向量化表示](./resources/7_3.png)

```py
import numpy as np

def cosine_similarity(a, b):
    """余弦相似度"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# 示例向量
a = np.array([0.2, 0.8])
b = np.array([0.3, 0.7])
c = np.array([0.8, 0.2])

print(f"A 与 B 的余弦相似度: {cosine_similarity(a, b)}")
print(f"B 与 C 的余弦相似度: {cosine_similarity(b, c)}")
```

#### 2.3.2 选择合适的 Embedding 模型

不同的 Embedding 模型对问题与文档切片的相似度也是不同的。

编写测试函数：
```py
#mylib\rag.py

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
```

对不同模型进行对比测试：

```py
#example\7_4_compare_embedding_model.py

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
```

上述示例展示了不同模型计算出的相似度不同，还可以使用 Ragas 从实际应用的角度进行评测。

编写比较函数：

```py
#mylib\rag.py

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
        query_engine = index.as_query_engine(streaming=True, similarity_top_k=5)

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
```

进行比较：

```py
#example\7_4_compare_embedding_model.py

# 准备测试数据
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
```

#### 2.3.3 选择合适的向量数据库

##### 2.3.3.1 内存向量存储

最简单的方式是使用 LlamaIndex 内置的内存向量存储。

```py
#example\7_5_vector_db.py

from llama_index.core import VectorStoreIndex
# 创建内存向量索引
index = VectorStoreIndex.from_documents(documents)
```

- 优点：快速上手，适合开发测试。
- 缺点：数据无法持久化，受限于内存大小。


##### 2.3.3.2 本地向量存储库

当数据量增大时，可以使用开源的向量数据库，如 [Milvus](https://milvus.io/zh)、[Qdrant](https://qdrant.org.cn/documentation/)、[Faiss](https://faiss.com.cn/)等。这些数据库提供了数据持久化和高效检索能力。

- 优点：功能完整、可控性强，适用于小规模应用。
- 缺点：需要自行部署维护。

##### 2.3.3.3 云服务向量存储

|维度|优点|缺点|
|-|-|-|
|运维|免运维，自动处理扩缩容、备份、升级。|依赖云厂商，出问题只能等待官方修复。|
|成本|初期投入低，按需付费，无闲置浪费。|长期大规模使用成本可能更高，有隐藏的流量费。|
|性能|高性能有SLA保障，支持弹性扩展。|存在网络延迟，不如本地部署稳定。|
|控制权|开箱即用，无需关心底层。|定制化能力弱，存在供应商锁定风险。|
|安全|提供VPC、加密等企业级安全能力。|数据主权不在自己手中，特定行业有合规风险。|


### 2.4 检索召回阶段

检索阶段会遇到的主要问题是：很难从众多文档切片中，找出与用户问题最相关、且包含正确答案信息的片段。

解决方法：

1. 检索前：由于很多用户的问题描述是不完整、甚至有歧义的，需要想办法还原用户真实意图，提升检索效果。
2. 检索后：可能会召回一些无关信息，需要排除干扰，避免影响答案生成。

<table border="1">
  <thead>
    <tr>
      <th>时机</th>
      <th>改进策略</th>
      <th>示例</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="7">检索前</td>
      <td>问题改写</td>
      <td>「附近有好吃的餐厅吗？」=> 「请推荐我附近的几家评价较高的餐厅」</td>
    </tr>
    <tr>
      <td>问题扩写 <em>通过增加更多信息，让检索结果更全面</em></td>
      <td>「张伟是哪个部门的？」=> 「张伟是哪个部门的？他的联系方式、职责范围、工作目标是什么？」</td>
    </tr>
    <tr>
      <td>基于用户画像扩展上下文 <em>结合用户信息、行为等数据扩写问题</em></td>
      <td>内容工程师提问「工作注意事项」=> 「内容工程师有哪些工作注意事项」 项目经理提问「工作注意事项」=> 「项目经理有哪些工作注意事项」</td>
    </tr>
    <tr>
      <td>提取标签 <em>提取标签，用于后续标签过滤+向量相似度检索</em></td>
      <td>「内容工程师有哪些工作注意事项」=> <ul><li>标签过滤：{"岗位": "内容工程师"}</li><li>向量检索：「内容工程师有哪些工作注意事项」</li></ul></td>
    </tr>
    <tr>
      <td>反问用户</td>
      <td>「工作职责是什么」=> 大模型反问：「请问你想了解哪个岗位的工作职责」 <em>实现反问的提示词可以参考：</em><a href="https://help.aliyun.com/zh/model-studio/use-cases/create-an-ai-shopping-assistant">10分钟构建能主动提问的智能导购</a></td>
    </tr>
    <tr>
      <td>思考并规划多次检索</td>
      <td>「张伟不在，可以找谁」 => 大模型思考规划： => task_1：张伟的职责是什么, task_2：${task_1_result}职责的人有谁 => 按顺序执行多次检索</td>
    </tr>
    <tr>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <td rowspan="3">检索后</td>
      <td>重排序 ReRank + 过滤 <em>多数向量数据库会考虑效率，牺牲一定精确度，召回的切片中可能有一些实际相关性不够高</em></td>
      <td>chunk1、chunk2...、chunk10  => chunk 2、chunk4、chunk5</td>
    </tr>
    <tr>
      <td>滑动窗口检索 <em>在检索到一个切片后，补充前后相邻的若干个切片。这样做的原因是：相邻切片之间往往存在语义联系，仅看单个切片可能会丢失重要信息。</em> <em>滑动窗口检索确保了不会因为过度切分而丢失文本间的语义连接。</em></td>
      <td>常见的实现是句子滑动窗口，你可以用下方的简化形式来理解： 假设原始文本为：ABCDEFG（每个字母代表一个句子） 当检索到切片：D 补充相邻切片后：BCDEF（前后各取2个切片） 这里的BC和EF是D的上下文。比如：<ul><li>BC可能包含解释D的背景信息</li><li>EF可能包含D的后续发展或结果</li><li>这些上下文信息能帮助你更准确地理解D的完整含义</li></ul>通过召回这些相关的上下文切片，你可以提高检索结果的准确性和完整性。</td>
    </tr>
    <tr>
      <td>...</td>
      <td>...</td>
    </tr>
  </tbody>
</table>

#### 2.4.1 问题改写

问题改写就像是帮助系统更好地理解用户意图。比如当你问"找张伟"时，系统可以把问题改写为更完整的形式，比如"请告诉我公司中所有叫张伟的员工及其所在部门"。这样的改写不仅能提高检索的准确性，还能让回答更加全面。

使用的配置：
```py
#example\7_6_retrieval.py

# 加载文档
documents = SimpleDirectoryReader('./docs/markdown').load_data()

# 配置文档分割器
sentence_splitter = SentenceSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

# 文档分割
sentence_nodes = sentence_splitter.get_nodes_from_documents(documents)

# 构建索引
sentence_index = VectorStoreIndex(sentence_nodes, embed_model=Settings.embed_model)

question = '张伟是哪个部门的'
ground_truth = '''公司有三名张伟，分别是：
- 教研部的张伟：职位是教研专员，邮箱 zhangwei@educompany.com。
- 课程开发部的张伟：职位是课程开发专员，邮箱 zhangwei01@educompany.com。
- IT部的张伟：职位是IT专员，邮箱 zhangwei036@educompany.com。
'''
```

**不改写问题，直接检索：**

```py
#example\7_6_retrieval.py

query_engine = sentence_index.as_query_engine(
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
print(f"❓ 用户问题: {question}\n")
streaming_response = query_engine.query(question)

print("\n💭 AI回答:")
print("-" * 40)
streaming_response.print_response_stream()
print("\n")

# 显示参考文档
print("\n📚 参考依据:")
print("-" * 40)
for i, node in enumerate(streaming_response.source_nodes, 1):
    print(f"\n文档片段 {i}:")
    print(f"相关度得分: {node.score:.4f}")
    print("-" * 30)
    print(node.text)

# 评估结果
print("\n📊 回答质量评估:")
print("-" * 40)
evaluation_score = evaluate_result(question, streaming_response, ground_truth)
display(evaluation_score)
```

> 得益于大模型或 embedding 模型的进步，这里有可能会正确给出所有张伟的信息。但是在某些情况下，召回的信息中不一定包含你需要的张伟的信息，会导致回答不够全面。

下面介绍使用大模型进行问题改写的方式：

##### 2.4.1.1 使用大模型扩充用户问题

```py
#example\7_6_retrieval.py

# 使用大模型扩充用户问题
query_gen_str = """\
系统角色设定:
你是一个专业的问题改写助手。你的任务是将用户的原始问题扩充为一个更完整、更全面的问题。

规则：
1. 将可能的歧义、相关概念和上下文信息整合到一个完整的问题中
2. 使用括号对歧义概念进行补充说明
3. 添加关键的限定词和修饰语
4. 确保改写后的问题清晰且语义完整
5. 对于模糊概念，在括号中列举主要可能性

原始问题:
{query}

请生成一个综合的改写问题，确保：
- 包含原始问题的核心意图
- 涵盖可能的歧义解释
- 使用清晰的逻辑关系词连接不同方面
- 必要时使用括号补充说明

输出格式：
[综合改写] - 改写后的问题
"""

from llama_index.core.prompts.base import PromptTemplate
query_gen_prompt = PromptTemplate(query_gen_str)

def generate_queries(query: str):
    response = Settings.llm.predict(
        query_gen_prompt, query=query
    )
    return response

# 生成扩展查询
print("\n🔍 原始问题:")
print(f"   {question}")
query = generate_queries(question)
print("\n📝 扩展查询:")
print(f"   {query}\n")

# 创建查询引擎
query_engine = sentence_index.as_query_engine(
    streaming=True,
    similarity_top_k=5
)
# 执行查询
response = query_engine.query(query)

print("💭 AI回答:")
print("-" * 40)
response.print_response_stream()
print("\n")

# 显示参考文档
print("\n📚 参考依据:")
print("-" * 40)
for i, node in enumerate(response.source_nodes, 1):
    print(f"\n文档片段 {i}:")
    print(f"相关度得分: {node.score:.4f}")
    print("-" * 30)
    print(node.text)

# 评估结果
print("\n📊 回答质量评估:")
print("-" * 40)
evaluation_score = evaluate_result(query, response, ground_truth)
display(evaluation_score)
```

##### 2.4.1.2 将单一查询改写为多步骤查询

经过大模型改写后的问题能获得更好的检索效果，但是对于某些复杂问题，仅仅改写还不够。

还可以把复杂的问题拆解成简单的步骤。LlamaIndex 提供了了两个工具来实现这个功能：

- StepDecomposeQueryTransform：把一个复杂问题分解成多个子问题。如："张伟是哪个部门的?",它会先分解为：
    1. "公司里有几个叫张伟的员工？"
    2. "这些张伟分别在哪些部门？"
这样可以更全面的获取所有张伟的信息。

- MultiStepQueryEngine：按顺序处理这些子问题。先获取公司所有张伟的信息，然后查询每个张伟的部门信息，最后把答案整合为一个完成的回答。

> 需要多次调用大模型，**会消耗更多 Token**。

```py
#example\7_6_retrieval.py

# 将单一查询改写为多步骤查询
from llama_index.core.indices.query.query_transform.base import (
    StepDecomposeQueryTransform,
)
step_decompose_transform = StepDecomposeQueryTransform(verbose=True)
# set Logging to DEBUG for more detailed outputs
from llama_index.core.query_engine import MultiStepQueryEngine
query_engine = sentence_index.as_query_engine(streaming=True,similarity_top_k=5,
    llm=OpenAILike(
        model="deepseek-v4-flash",
        api_base="https://api.deepseek.com",
        api_key=os.getenv("API_KEY"),
        is_chat_model=True
    ))
query_engine = MultiStepQueryEngine(
    query_engine=query_engine,
    query_transform=step_decompose_transform,
    index_summary="公司人员信息",
)
print(f"❓ 用户问题: {question}\n")
print("🤖 AI正在进行多步查询...")
response = query_engine.query(question)
print("\n📚 参考依据:")
print("-" * 40)
for i, node in enumerate(response.source_nodes, 1):
    print(f"\n文档片段 {i}:")
    print("-" * 30)
    print(node.text)

# 评估结果
print("\n📊 多步查询评估结果:")
print("-" * 40)
evaluation_score = evaluate_result(question, response, ground_truth)
display(evaluation_score)
```

##### 2.4.1.3 用假设文档来增强检索（HyDE）

假设文档：HyDE（Hypothetical Document Embeddings）是一个独特的方法。

工作方式：

1. 先让大模型基于问题编一个“假想的答案文档”。
2. 用假想文档来检索真实文档。
3. 用检索到的真实文档生成实际答案。

```py
#example\7_6_retrieval.py


```

LlamaIndex提供了灵活的控制机制优化这个过程：

- HyDEQueryTransform类允许精确控制假想文档的生成：
    - 自定义LLM：通过llm使用不同的大模型及其配置。
    - 提示词模板：通过hyde_prompt自定义提示词模板，可以精确控制输出的格式和内容。
    - 查询策略：通过include_original决定是否将原始查询与假想文档结合使用。

- TransformQueryEngine作为查询引擎的包装器：
    1. 先调用HyDEQueryTransform生成假想文档。
    2. 使用假想文档进行向量检索。
    3. 最后返回查询结果。

#### 2.4.2 提取标签增强检索

在向量检索的基础上，还可以添加标签过滤来提升检索精度。

关键场景：
1. 建立索引时，从文档切片中提取结构化标签。
2. 检索时，从用户问题中提取对应标签进行过滤。

```py
#example\7_7_extract_tag.py

client = OpenAI(
    api_key=os.getenv("API_KEY"), 
    base_url="https://api.deepseek.com"
)


system_message = """你是一个标签提取专家。请从文本中提取结构化信息，并按要求输出标签。
---
【支持的标签类型】
- 人名
- 部门名称
- 职位名称
- 技术领域
- 产品名称
---
【输出要求】
1. 请用 JSON 格式输出，如：[{"key": "部门名称", "value": "教研部"}]
2. 如果某类标签未识别到，则不输出该类
---
待分析文本如下：
"""
def extract_tags(text):
    completion = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[
            {'role': 'system', 'content': system_message},
            {'role': 'user', 'content': text}
        ],
        response_format={"type": "json_object"}
    )
    return completion.choices[0].message.content

# 示例1：人事文档
hr_text = """张明是我们AI研发部的技术主管，他带领团队开发了新一代智能对话平台 ChatMax，在自然语言处理领域有着丰富经验。如果您需要了解项目细节，可以直接联系他。"""
print("人事文档标签提取结果：")
print(extract_tags(hr_text))

# 示例2：技术文档
tech_text = """本论文提出了一种基于深度学习的图像识别算法，在医疗影像分析中取得了突破性进展。该算法已在北京协和医院的CT诊断系统中得到应用。"""
print("\n技术文档标签提取结果：")
print(extract_tags(tech_text))
```

建立索引时，可以把这些标签和文档切片一起存储，检索时：

1. 从问题中提取标签
2. 先用标签过滤出相关的文档切片。
3. 用向量相似度检索出最相关的内容。

这种**标签过滤 + 向量检索**的组合方式，能答复提升检索的精确性，**特别是在处理结构化程度较高的企业文档时**。


#### 2.4.3 重排序

有时候检索到的文档切片并不一定足够相关，大模型无法给出正确的回答。

这时可以先从向量数据库中召回更多的文档切片（设初始文档切片数量为 k），再使用大模型对这些切片进行重排序，并筛选出最相关的 k 条参考信息。

```py
#example\7_8_rerank.py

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
```


### 2.5 生成答案阶段

使用上述方式优化RAG应用后，最终的答案可能还不能令你满意：

1. 没有检索到相关信息，大模型捏造答案。
2. 检索到了相关信息，但大模型没有按照要求生成答案。
3. 检索到了相关信息，大模型也给出了答案，但是不够全面。

解决方案：
1. 选择合适的大模型
    1. 简单的信息查询总结：使用小参数量的模型足矣。
    2. 需要完成较复杂的逻辑推理：选择参数量更大、推理能力更强的大模型。
    3. 需要查阅大量的文档片段：选择上下文长度更大的模型。
    4. 面向一些非通用领域：使用面向特定领域训练的模型。
2. 充分优化提示词模板：
    1. 明确要求不编造答案。
    2. 添加内容分隔标记，把提示词和检索切片明确分开。
    3. 根据问题类型调整模板。
3. 调整大模型参数：
    1. 希望大模型对相同问题给出尽可能相同的回答，可以传入相同的 **seed**。
    2. 希望大模型回答问题时不要总用重复的句子，可以**调高persence_penalty**。
    3. 希望查询事实性的内容，可以降低 **temperature** 和 **top_p** ；需要查询创造性内容，可以将其调高。
    4. 需要限制字数、控制成本或减少响应时间，可以**降低 max_tokens**，但该参数过小时，可能导致输出截断；需要成成大段文本时可以调高该参数。
4. 调优大模型：
    日后再议。

> 可以查询你使用的大模型的技术文档获取更多信息。


## 3. 其他

还有一些其他优化RAG的方式，课程中没有提及，但是题库中出现了，所以这里补充一些，如：

### 3.1 Multi-Query（多路召回）

Multi-Query是RAG系统中的一种查询优化策略。

- 核心目的：通过扩展查询来提升信息检索的召回率和全面性。

- 工作方式：利用大语言模型（LLM）将用户的原始问题改写成多个不同角度或表述方式的查询。然后用这些查询去并行检索，最后将结果汇总并去重。

- 与查询分解（Decomposition）的区别：Multi-Query是“查询扩展”，保持原意图不变，改变表述方式；而查询分解（Decomposition）则是“查询重写”，将复杂问题拆解成多个独立的子问题。


### 3.2 查询分解（Decomposition）

查询分解是RAG（检索增强生成）系统中一种重要的查询优化策略。它的核心思想是：将一个复杂的、包含多个子问题的原始查询，拆解成若干个更简单、更具体、易于检索的子查询（Sub-queries）。

这个过程可以理解为“化整为零，各个击破”。与“多查询（Multi-Query）”保持原意图、变换表述方式不同，查询分解的核心在于改变查询的结构和意图。


### 3.3  Step-Back（问题摘要）

Step-Back是一种名为 “Step-Back Prompting”（后退一步提示） 的提示工程技术。这项技术由 Google DeepMind 提出，旨在通过抽象思维来提升大语言模型处理复杂问题的能力。

它的核心思想是，在面对一个具体、细节繁多的问题时，不急于直接作答，而是先引导模型“后退一步”，提出一个更宏观、更抽象的“退一步问题”。通过回答这个抽象问题，模型能推导出解决原始问题所需的高层概念或基本原理，再用这些原理来指导推理，从而得出更准确的答案。


### 3.4 RAG-Fusion（问题过滤融合）

RAG-Fusion是一种为了解决传统RAG系统局限而生的高级检索增强生成技术。

传统RAG的局限：它直接使用用户原始问题去检索，当问题表述模糊或不够精确时，容易导致检索结果不相关，即“垃圾进，垃圾出”。

RAG-Fusion / FusionRAG的解决方案：它不依赖单一查询，而是从多个角度生成问题，融合多方检索结果，最后过滤掉不相关内容，从而显著提升信息覆盖率和答案质量。


### 3.5 CRAG
CRAG（Corrective Retrieval Augmented Generation，即纠正性检索增强生成） 是一种旨在提升检索增强生成（RAG）系统鲁棒性和准确性的方法。它的核心思想是在传统RAG的“检索-生成”流程中，引入一个纠错与补充环节。

CRAG将RAG的流程从“检索 → 生成”升级为 “检索 → 评估 → 纠错补充 → 生成” 。

当评估器认为检索到的文档不相关或质量很低时，CRAG会启动“纠错”机制，通过进行“大规模网络搜索（large-scale web searches）”来**获取更广泛的外部信息**，以此补充或替代原有知识库的不足。