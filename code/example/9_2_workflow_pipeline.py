#example\9_2_workflow_pipeline.py

import os

from mylib.load_config import load_key
load_key()

"""
模式一：流水线（Pipeline） - 场景：课程快速检查流程
目标：用户提交一篇课程初稿，系统按顺序完成
1) 提取课程中的代码 -> 2) 验证代码可执行性 -> 3) 生成代码检查报告
"""
import asyncio
from agentscope.message import Msg
from agentscope.pipeline import sequential_pipeline
from agentscope.formatter import DeepSeekMultiAgentFormatter
from agentscope.model import OpenAIChatModel
from agentscope.agent import ReActAgent

def create_agent(
    name: str,
    sys_prompt: str,
    model_name: str = "deepseek-v4-flash",
    multi_agent: bool = True,
) -> ReActAgent:
    """Create a ReActAgent with a DashScope chat model.

    The API key is read from ``DASHSCOPE_API_KEY``; a placeholder is used if absent
    so that the script remains runnable in dry-run/demo environments.
    """

    model = OpenAIChatModel(
        #model_name="deepseek-chat",
        model_name=model_name,
        api_key=os.environ.get("API_KEY"),
        client_kwargs={"base_url" : "https://api.deepseek.com"},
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

async def run_pipeline() -> None:
    # 节点A：代码提取 Agent
    # multi_agent=True 是 AgentScope 中的一个配置，用于确保 Agent 之间的通信格式兼容，
    # 是构建工作流和多智能体系统的推荐设置。
    code_extractor = create_agent(
        name="代码提取器",
        sys_prompt=(
            "你是代码提取专家。请从用户提供的课程文本中，精确地提取出所有 Python 代码块。"
            "只输出代码，不要有任何其他解释。"
        ),
        model_name="deepseek-v4-flash",
        multi_agent=True,
    )
    code_extractor.set_console_output_enabled(False)

    # 节点B：代码验证 Agent (可调用外部工具)
    code_validator = create_agent(
        name="代码验证器",
        sys_prompt=(
            "你是代码执行与验证专家。你将接收到代码文本。请使用代码解释器来执行它。"
            "报告代码是否能成功运行，如果不能，请指出错误。"
        ),
        # 此处可以配置 code_validator 使用你在第二节学过的代码解释器工具
        model_name="deepseek-v4-flash",
        multi_agent=True,
    )
    code_validator.set_console_output_enabled(False)

    # 节点C：报告生成 Agent
    report_generator = create_agent(
        name="报告生成器",
        sys_prompt=(
            "你是审阅报告撰写助理。根据上一步的代码验证结果，为课程设计师生成一份简洁明了的检查报告。"
        ),
        model_name="deepseek-v4-flash",
        multi_agent=True,
    )
    report_generator.set_console_output_enabled(False)

    agents = [code_extractor, code_validator, report_generator]

    course_draft = (
        "这是我们的新课程。第一部分是`print('Hello, World!')`。"
        "第二部分是一个有问题的代码`x = 1 / 0`。"
    )
    result = await sequential_pipeline(
        agents=agents,
        msg=Msg("user", course_draft, "user"),
    )

    print("=" * 50)
    print("流水线输出：")
    print(result)
    print("=" * 50)

asyncio.run(run_pipeline())