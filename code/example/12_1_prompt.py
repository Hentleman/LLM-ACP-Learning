#example\12_1_prompt.py

from mylib.load_config import load_key
load_key()

import os
import asyncio
from tools.read_file import read_file
from agentscope.agent import ReActAgent
from agentscope.formatter import DeepSeekChatFormatter
from agentscope.memory import InMemoryMemory
from agentscope.message import Msg
from agentscope.model import OpenAIChatModel
from agentscope.tool import Toolkit

async def main():
    toolkit = Toolkit()
    toolkit.register_tool_function(read_file)

    agent = ReActAgent(
        name="Course Reviewer",
        sys_prompt="你是一个AI助手，能够帮助用户完成各种任务。",
        model=OpenAIChatModel(
            model_name="deepseek-v4-flash",
            api_key=os.environ.get("API_KEY"),
            client_kwargs={"base_url" : "https://api.deepseek.com"}
        ),
        formatter=DeepSeekChatFormatter(),
        toolkit=toolkit,
        memory=InMemoryMemory(),
        max_iters=8,
    )

    # 关闭中间过程的控制台输出（工具调用、JSON 等），只保留最终结果
    agent.set_console_output_enabled(False)

    response = await agent(Msg("user",
        "帮我审查一下 ./docs/Python数据分析实战.ipynb，看看质量怎么样、能不能发布。",
        "user"))

    # 从返回的 Msg 对象中提取纯文本内容
    print(response.get_text_content())

asyncio.run(main())

