#example\9_4_workflow_parallel.py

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
模式三：并行执行（Parallel Execution） - 场景：课程完整审阅
将独立的审阅子任务并行执行：代码检查、事实核对、教学法评估、语言风格检查。
示例使用 fanout_pipeline 并行收集报告，再由合成 Agent 汇总。
"""
import asyncio
from typing import List
from agentscope.message import Msg
from agentscope.pipeline import fanout_pipeline

async def run_parallel() -> None:
    # 四个独立子任务的“专家”Agent
    code_checker = create_agent(
        name="代码检查员",
        sys_prompt="验证课程中的代码是否正确无误，并给出修复建议。",
        model_name="deepseek-v4-flash",
        multi_agent=True,
    )
    code_checker.set_console_output_enabled(False)
    
    fact_checker = create_agent(
        name="事实核查员",
        sys_prompt="核对课程中的技术概念、函数解释是否准确，引用是否规范。",
        model_name="deepseek-v4-flash",
        multi_agent=True,
    )
    fact_checker.set_console_output_enabled(False)
    
    pedagogy_evaluator = create_agent(
        name="教学法评估师",
        sys_prompt="评估课程的难度曲线、案例趣味性和练习有效性。",
        model_name="deepseek-v4-flash",
        multi_agent=True,
    )
    pedagogy_evaluator.set_console_output_enabled(False)
    
    style_editor = create_agent(
        name="风格编辑",
        sys_prompt="根据公司风格指南，检查并报告语言风格、术语一致性问题。",
        model_name="deepseek-v4-flash",
        multi_agent=True,
    )
    style_editor.set_console_output_enabled(False)

    experts = [code_checker, fact_checker, pedagogy_evaluator, style_editor]

    course_content = "这是我们新开发的 Python 数据分析入门课..."
    msgs = await fanout_pipeline(
        agents=experts,
        msg=Msg("user", course_content, "user"),
        enable_gather=True,
    )

    # 汇总 Agent
    summarizer = create_agent(
        name="总编辑",
        sys_prompt="将来自多位专家的审阅意见汇总成一份结构清晰、条理分明的总审阅报告。",
        model_name="deepseek-v4-flash",
        multi_agent=True,
    )
    summarizer.set_console_output_enabled(False)

    #print(msgs)
    merged_text: List[str] = [m.content[0]["text"] for m in msgs if m.content[0]["type"] == "text"]
    prompt = "\n\n".join(merged_text)
    summary = await summarizer(Msg("user", prompt, "user"))

    print("=" * 50)
    print("并行执行输出：")
    print(summary.content)
    print("=" * 50)

asyncio.run(run_parallel())