#example\12_6_create_skill.py

from mylib.load_config import load_key
load_key()

import os
import asyncio
from tools.read_file import read_file
from agentscope.tool import Toolkit, ToolResponse
from agentscope.message import TextBlock
from agentscope.agent import ReActAgent
from agentscope.formatter import DeepSeekChatFormatter
from agentscope.memory import InMemoryMemory
from agentscope.message import Msg
from agentscope.model import OpenAIChatModel

# 定义写文件工具（与 1.1 的 read_file 对称）
async def write_file(path: str, content: str) -> ToolResponse:
    """将内容写入指定路径的文件。如果目录不存在则自动创建。"""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return ToolResponse(content=[TextBlock(type="text", text=f"已写入 {path}")])

# 1. 注册工具和 Skill
#    read_file 让 Agent 能读取 SKILL.md 获取创建指南
#    write_file 让 Agent 能将生成的 Skill 写入文件
toolkit = Toolkit()
toolkit.register_tool_function(read_file)
toolkit.register_tool_function(write_file)
toolkit.register_agent_skill("skills/skill-creator")
print(toolkit.get_agent_skill_prompt())

# 2. 创建 Skill 生成 Agent
creator = ReActAgent(
    name="SkillCreator",
    sys_prompt="你是一个 Agent Skill 设计师。",
    model=OpenAIChatModel(
        model_name="deepseek-v4-flash",
        api_key=os.environ.get("API_KEY"),
        client_kwargs={"base_url" : "https://api.deepseek.com"}
    ),
    formatter=DeepSeekChatFormatter(),
    toolkit=toolkit,
    memory=InMemoryMemory(),
    max_iters=12,
)

# 3. 用自然语言描述需求，Agent 自动生成 Skill
creator.set_console_output_enabled(False)

response = asyncio.run(creator(Msg(
    "user",
    "帮我创建一个审核 REST API 文档的 Skill。先写出初稿"
    "要检查：1. 所有端点是否有示例请求和响应；"
    "2. 错误码是否有说明；3. 参数是否有类型标注。",
    "user",
)))
print(response.get_text_content())
