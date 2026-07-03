#example\12_5_load_skill.py

from mylib.load_config import load_key
load_key()

import os

# 读取 1.2.2 创建的 README.md
with open("skills/course-review/README.md", "r", encoding="utf-8") as f:
    original_content = f.read()

# 添加 YAML frontmatter
frontmatter = """\
---
name: course-review
description: |
  审查课程内容的技术准确性、代码正确性和教学质量。
  当用户要求审查、审计或评估现有的课程或培训材料时使用此技能。
---

"""

with open("skills/course-review/SKILL.md", "w", encoding="utf-8") as f:
    f.write(frontmatter + original_content)

# 删除旧的入口文件
os.remove("skills/course-review/README.md")

print("已将 README.md 升级为 SKILL.md（含 YAML frontmatter）")



# 注册skill并查看生成的prompt
from agentscope.tool import Toolkit
from tools.read_file import read_file

# 1. 注册工具函数（复用 1.1 节定义的 read_file）
toolkit = Toolkit()
toolkit.register_tool_function(read_file)

# 2. 注册 Skill：传入包含 SKILL.md 的目录路径
toolkit.register_agent_skill("skills/course-review")

# 3. 查看框架为 Agent 生成的 Skill 提示
print(toolkit.get_agent_skill_prompt())



# 集成到ReActAgent并执行审查
import asyncio
from agentscope.agent import ReActAgent
from agentscope.formatter import DeepSeekChatFormatter
from agentscope.memory import InMemoryMemory
from agentscope.message import Msg
from agentscope.model import OpenAIChatModel

reviewer = ReActAgent(
    name="CourseReviewer",
    sys_prompt="你是一个课程质量审核员。",
    model=OpenAIChatModel(
        model_name="deepseek-v4-flash",
        api_key=os.environ.get("API_KEY"),
        client_kwargs={"base_url" : "https://api.deepseek.com"}
    ),
    formatter=DeepSeekChatFormatter(),
    toolkit=toolkit,  # Skill 提示会自动附加到 system prompt
    memory=InMemoryMemory(),
    max_iters=12,
)

reviewer.set_console_output_enabled(False)

# 审查转换后的 Markdown 文件，体积更小、响应更快
response = asyncio.run(reviewer(Msg("user", "审查 docs/Python数据分析实战.md", "user")))
print(response.get_text_content())