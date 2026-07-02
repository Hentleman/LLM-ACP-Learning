#mylib\memory.py

import os
from agentscope.agent import ReActAgent
from agentscope.memory import InMemoryMemory
from agentscope.formatter import DeepSeekChatFormatter
from agentscope.model import OpenAIChatModel

# 定义一个辅助函数，用于创建 Agent，方便后续课程使用
def create_agent(name: str, sys_prompt: str, **kwargs) -> ReActAgent:
    """一个创建 Agent 的辅助函数"""
    # 允许调用方覆盖默认 model/formatter/memory，避免重复绑定
    formatter = kwargs.pop("formatter", DeepSeekChatFormatter())
    model = kwargs.pop(
        "model",
        OpenAIChatModel(
            model_name="deepseek-v4-flash",
            api_key=os.environ.get("API_KEY"),
            client_kwargs={"base_url":"https://api.deepseek.com"},
            stream=True,
        ),
    )
    memory = kwargs.pop("memory", InMemoryMemory())

    return ReActAgent(
        name=name,
        sys_prompt=sys_prompt,
        model=model,
        formatter=formatter,
        memory=memory, # 默认使用最简单的内存缓冲区
        **kwargs,
    )