#example\11_4_vector_based_retrieval.py

from mylib.load_config import load_key
load_key()

import os
import asyncio
from mylib.memory import create_agent
from agentscope.message import Msg
from agentscope.memory import Mem0LongTermMemory
from agentscope.model import OpenAIChatModel

# 1. 初始化长期记忆模块
# 它需要一个语言模型（用于内部处理）和一个嵌入模型
from mem0.vector_stores.configs import VectorStoreConfig

# 为 Qdrant 本地向量库指定与 bge-small-zh-v1.5 一致的维度（512）
vector_store = VectorStoreConfig(
    config={
        "on_disk": False,
        "embedding_model_dims": 512,
    }
)

from agentscope.embedding._embedding_base import EmbeddingModelBase
from agentscope.embedding._embedding_response import EmbeddingResponse

class LocalHuggingFaceEmbedding(EmbeddingModelBase):
    """把 llama_index 的 HuggingFaceEmbedding 包成 AgentScope 能用的"""

    supported_modalities: list[str] = ["text"]

    def __init__(self, model_name: str, dimensions: int = 512):
        super().__init__(model_name, dimensions)
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        self.model = HuggingFaceEmbedding(model_name=model_name)

    async def __call__(self, text, **kwargs):
        # AgentScope 固定调用 __call__(text_list)
        texts = [t["text"] if isinstance(t, dict) else t for t in text]
        embeddings = self.model.get_text_embedding_batch(texts)
        return EmbeddingResponse(embeddings=embeddings)

long_term_memory = Mem0LongTermMemory(
    agent_name="Writer",
    user_name="user",
    model=OpenAIChatModel(
            model_name="deepseek-v4-flash",
            api_key=os.environ.get("API_KEY"),
            client_kwargs={"base_url":"https://api.deepseek.com"},
            stream=False,
    ),
    embedding_model = LocalHuggingFaceEmbedding(
        model_name="..\\models\\bge-small-zh-v1.5",
        dimensions=512,
    ),
    vector_store_config=vector_store,
)

# 2. 创建一个装备了长期记忆的 Agent
ltm_agent_static = create_agent(
    name="LTM_Writer_Static",
    sys_prompt="你是一个拥有长期记忆的课程编写员。",
    long_term_memory=long_term_memory,
    long_term_memory_mode="static_control", # 关键参数：设置为静态控制模式
)


async def run_ltm_static_test():
    # 对话一：存入一个关键信息
    msg1 = Msg("user", "记住，我们正在写一篇 Pandas 数据分析课程，目前已经写完初稿。", "user")
    print(f"[{msg1.name}]: {msg1.content}")
    reply1 = await ltm_agent_static(msg1)
    print(f"[{reply1.name}]: {reply1.content}")
    # 在这一步之后，对话内容会被自动存入长期记忆

    print("\n" + "="*20 + " 模拟新的一次会话 " + "="*20 + "\n")

    # 清空 Agent 的短期记忆，模拟一次全新的会话
    await ltm_agent_static.memory.clear()
    print("Agent 的短期记忆已被清空。")

    # 对话二：提出一个相关问题
    # Agent 在回复前，会用问题“这门课适合谁？”去长期记忆中检索
    msg2 = Msg("user", "我们上次的工作进度到哪儿了？", "user")
    print(f"[{msg2.name}]: {msg2.content}")
    reply2 = await ltm_agent_static(msg2)
    print(f"[{reply2.name}]: {reply2.content}")
    print("\n注意: 即使短期记忆被清空，Agent 依然能回答正确，因为它从长期记忆中检索到了相关信息。")

asyncio.run(run_ltm_static_test())


# 让Agent主动管理记忆
# 复用之前创建的 long_term_memory 实例
# 重新创建一个 Agent，这次使用 agent_control 模式
from textwrap import dedent
ltm_agent_active = create_agent(
    name="LTM_Writer_Active",
    sys_prompt=dedent(
        "你是一个拥有主动记忆管理能力的课程编写员。\n"
        "你可以使用以下工具来管理你的长期记忆：\n"
        "- `record_to_memory(data: str)`: 将一段重要的信息记录到长期记忆中。\n"
        "- `retrieve_from_memory(query: str) -> str`: 根据查询从长期记忆中检索相关信息。\n"
        "在回答问题前，先思考是否需要检索记忆。在对话结束后，思考是否有关键信息需要记录。"
    ),
    long_term_memory=long_term_memory,
    long_term_memory_mode="agent_control", # 关键参数：设置为 Agent 控制模式
)


async def run_ltm_active_test():
    # 对话一：Agent 自主决定记录信息
    msg1 = Msg("user", "课程的写作风格必须非常严谨和学术化，这是一个核心要求。", "user")
    print(f"[{msg1.name}]: {msg1.content}")
    reply1 = await ltm_agent_active(msg1)
    # Agent 在这里的思考过程中，会判断“核心要求”是重要信息，并调用 record_to_memory 工具
    print(f"[{reply1.name}]: {reply1.content}")
    
    print("\n" + "="*20 + " 模拟一次新的会话 " + "="*20 + "\n")
    await ltm_agent_active.memory.clear()

    # 对话二：Agent 自主决定检索信息
    msg2 = Msg("user", "我忘了，我们课程的写作风格是什么来着？", "user")
    print(f"[{msg2.name}]: {msg2.content}")
    reply2 = await ltm_agent_active(msg2)
    # Agent 在这里的思考过程中，会先调用 retrieve_from_memory(query="写作风格")，再根据检索结果生成回答
    print(f"[{reply2.name}]: {reply2.content}")

#asyncio.run(run_ltm_active_test())