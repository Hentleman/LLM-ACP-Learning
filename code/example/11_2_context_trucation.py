#example\11_2_context_trucation.py

from mylib.load_config import load_key
load_key()

import asyncio
import tiktoken
from mylib.memory import create_agent
from agentscope.message import Msg
from agentscope.formatter import DeepSeekChatFormatter
from agentscope.token import OpenAITokenCounter

tokenizer = tiktoken.get_encoding("cl100k_base")
token_counter = OpenAITokenCounter("deepseek-v4-flash")  

truncated_formatter = DeepSeekChatFormatter(
    token_counter=token_counter,
    max_tokens=40,
)

# 创建一个使用该 Formatter 的 Agent
truncation_agent = create_agent(
    name="Trunk",
    sys_prompt="你是一个健忘的机器人，你只能记住最近发生的事情。",
    # 将默认的 formatter 替换为我们刚刚创建的带截断功能的 formatter
    formatter=truncated_formatter
)

async def run_truncation_test():
    # 进行多轮对话，故意让上下文变长
    await truncation_agent(Msg("user", "规则A：所有回答必须是陈述句。", "user"))
    await truncation_agent(Msg("user", "规则B：不能使用“你”或“我”。", "user"))
    await truncation_agent(Msg("user", "规则C：回答要尽量简短。", "user"))
    await truncation_agent(Msg("user", "规则D：数字必须用大写汉字表示。", "user"))
    
    print("经过多轮对话后，Agent 的记忆（理论上很长）：")
    for m in await truncation_agent.memory.get_memory():
        print(f"- [{m.role}] {m.name}: {m.content}")
        
    print("\n" + "="*20 + "\n")
    
    # 提出一个问题，测试 Agent 是否还记得最早的规则 A
    reply = await truncation_agent(Msg("user", "请总结一下所有规则。", "user"))
    
    print(f"[{reply.name}]: {reply.content}")
    print("\nAgent 很可能已经忘记了最早的“规则A”，因为它为了满足 max_tokens=40 的限制，从记忆的开头丢弃了最早的对话。")

asyncio.run(run_truncation_test())