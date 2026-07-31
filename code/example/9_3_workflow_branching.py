#example\9_3_workflow_branching.py

import os

from mylib.load_config import load_key
load_key()


import asyncio
from agentscope.model import OpenAIChatModel
from agentscope.formatter import DeepSeekMultiAgentFormatter
from agentscope.agent import ReActAgent
from agentscope.message import Msg

def create_agent(
    name: str,
    sys_prompt: str,
    model_name: str = "deepseek-v4-flash",
    multi_agent: bool = True,
) -> ReActAgent:

    model = OpenAIChatModel(
        model_name=model_name,
        api_key=os.environ.get("API_KEY"),
        client_kwargs={
            "base_url" : "https://api.deepseek.com"
        },
        stream=False,
        # DeepSeek V4 思考模式不支持 tool_choice，这里显式关闭思考模式
        generate_kwargs={"extra_body": {"thinking": {"type": "disabled"}}},
    )

    formatter = (
        DeepSeekMultiAgentFormatter() if multi_agent else DeepSeekMultiAgentFormatter()
    )

    return ReActAgent(
        name=name,
        sys_prompt=sys_prompt,
        model=model,
        formatter=formatter,
    )

"""
模式二：分支选择（Branching） - 场景：课程审阅任务分发
路由 Agent 读取审阅请求，选择以下分支之一：
1) code_check: 仅快速检查代码
2) style_guide: 按风格指南润色语言
3) full_review: 进行全面的多维度评审
"""

from typing import Literal
from pydantic import BaseModel, Field

class RouteChoice(BaseModel):
    choice: Literal["code_check", "style_guide", "full_review", None] = Field(
        description="根据用户意图选择分支：code_check/style_guide/full_review/None"
    )
    extra: str | None = Field(default=None, description="对任务的简要说明")
    
# Deepseek的思考模式不支持工具调用，因此这里使用非思考模式的模型
async def branch_code_check(user_msg: Msg) -> Msg:
    agent = create_agent(
        name="代码快检专家",
        sys_prompt="你是代码快检专家。根据用户需求，快速验证课程中的代码片段是否能运行。",
        model_name="deepseek-v4-flash",
        multi_agent=True,
    )
    agent.set_console_output_enabled(False)
    return await agent(user_msg)

async def branch_style_guide(user_msg: Msg) -> Msg:
    agent = create_agent(
        name="语言润色专家",
        sys_prompt="你是语言润色专家。请根据公司风格指南，改写和润色用户提供的课程文本。",
        model_name="deepseek-v4-flash",
        multi_agent=True,
    )
    agent.set_console_output_enabled(False)
    return await agent(user_msg)

async def branch_full_review(user_msg: Msg) -> Msg:
    agent = create_agent(
        name="首席评审",
        sys_prompt="你是首席评审。告知用户，你将启动一个包含代码、事实和教学法在内的全面评审流程。",
        model_name="deepseek-v4-flash",
        multi_agent=True,
    )
    agent.set_console_output_enabled(False)
    return await agent(user_msg)


async def run_branching() -> None:
    router = create_agent(
        name="审阅任务分发员",
        sys_prompt=(
            "你是课程审阅任务的分发员，根据用户输入选择分支：\n"
            "- 如果只是想检查代码，输出 code_check\n"
            "- 如果是想润色文笔，输出 style_guide\n"
            "- 如果是需要完整、全面的评审，输出 full_review\n"
            "仅通过结构化输出来表达你的选择，不要正文回答。"
        ),
        model_name="deepseek-v4-flash",
        multi_agent=False,
    )

    user_text = "这篇课程写的差不多了，帮我全面检查一下，特别是代码和难度。"
    
    res = await router(
        Msg("user", user_text, "user"),
        structured_model=RouteChoice,
    )
    choice = res.metadata.get("choice")

    if choice == "code_check":
        out = await branch_code_check(Msg("user", user_text, "user"))
    elif choice == "style_guide":
        out = await branch_style_guide(Msg("user", user_text, "user"))
    elif choice == "full_review":
        out = await branch_full_review(Msg("user", user_text, "user"))
    else:
        # 默认走全面评审，保证示例可运行
        out = await branch_full_review(Msg("user", user_text, "user"))

    print("=" * 50)
    print(f"分支选择：{choice}")
    print(out.content)
    print("=" * 50)

asyncio.run(run_branching())
