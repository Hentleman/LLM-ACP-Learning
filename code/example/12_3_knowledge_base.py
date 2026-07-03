#example\12_3_knowledge_base.py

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

# 创建目录
os.makedirs("skills\course-review", exist_ok=True)

# ---- 1. README.md：精简的入口文件 ----
# 只列审查流程和四个方向，用链接指向子文件
readme = """\
# 教程审查指南

## 审查流程

1. 提取 Notebook 目录结构，了解整体章节编排
2. 按章节逐段检查，每段对照以下四个方向
3. 汇总审查结果，输出结构化报告

## 审查方向

| 方向 | 详细规则 |
|------|---------|
| 代码可执行性 | 见 [code-quality.md](code-quality.md) |
| 内容准确性 | 见 [content-accuracy.md](content-accuracy.md) |
| 讲解风格 | 见 [style-guide.md](style-guide.md) |
| 过时 API | 见 [outdated-api.md](outdated-api.md) |

## 输出格式

每项检查给出：
- 状态：通过 / 不通过 / 需人工复核
- 位置：章节名 + 单元格编号
- 说明：具体问题描述和修改建议
"""

# ---- 2. code-quality.md：代码可执行性的详细检查项 ----
code_quality = """\
# 代码可执行性检查

## 检查清单

- [ ] 所有代码块能否在干净环境中从上到下顺序执行
- [ ] 依赖是否完整（如用了 openpyxl 但没有 `pip install` 单元格）
- [ ] 有没有未定义的变量、缺失的文件路径
- [ ] 数据文件是否随课程提供，或有明确的下载指引
- [ ] 长耗时操作（模型训练、大文件下载）是否有预期时间提示

## 常见问题

| 问题 | 示例 | 修复建议 |
|------|------|---------|
| 隐式依赖 | 代码中 `import openpyxl` 但未安装 | 在环境准备章节添加 `pip install openpyxl` |
| 路径硬编码 | `pd.read_csv('/home/user/data.csv')` | 改为相对路径或提供下载脚本 |
| 单元格顺序依赖 | Cell 10 使用了 Cell 15 才定义的变量 | 调整单元格顺序，确保自上而下可执行 |
"""

# ---- 3. content-accuracy.md：事实准确性的详细检查项 ----
content_accuracy = """\
# 内容准确性检查

## 检查清单

- [ ] 技术概念和 API 用法是否与最新官方文档一致
- [ ] 文字描述和代码实现是否一致（说用众数，代码是否真的用了众数）
- [ ] 重要术语首次出现时是否有简明解释
- [ ] 数字、公式、图表中的数据是否与代码输出吻合
- [ ] 外部链接是否有效，引用的论文/文档是否标注了版本或日期

## 常见问题

| 问题 | 示例 | 修复建议 |
|------|------|---------|
| 文字与代码不一致 | 文字说"用中位数填充"，代码用了 `mean()` | 统一为同一种方法 |
| 术语无解释 | 直接使用"embedding"未做任何说明 | 首次出现时括注中文释义 |
| API 版本过时 | 使用 `df.append()` | 参考 outdated-api.md 替换 |
"""

# ---- 4. style-guide.md：讲解风格的正例和反例 ----
style_guide = """\
# 讲解风格指南

## 规则一：禁止俏皮话

不得出现卖弄聪明的俏皮话、网络流行语、段子式表达。课程语气应当平实、专业、直接。

| 不合格 | 合格 |
|-------|------|
| "恭喜你解锁了新技能！🎉" | "到这里，你已经掌握了 X 的基本用法。" |
| "是不是有种开挂的感觉？" | "相比手动处理，这种方式效率明显更高。" |
| "这就像给模型开了天眼" | "这让模型能够访问外部数据源" |

## 规则二：禁止多余的情景描写

场景引入要点到即止——一两句话交代背景和问题即可，不要写小说式的铺垫。

| 不合格 | 合格 |
|-------|------|
| "周一早上九点，你端着咖啡走进办公室，阳光透过百叶窗洒在工位上……" | "主管给了你一份销售数据，要求本周完成分析报告。" |

**判断标准**：如果删掉某段描写后，读者对技术内容的理解不受任何影响，那这段描写就是多余的。

## 规则三：学习曲线

- 知识点遵循渐进式编排，不能跳跃过大
- 核心概念先动手再讲原理（先尝试，再解释）
- 开篇包含前言和课程目标
"""

# ---- 5. outdated-api.md：过时 API 对照表 ----
outdated_api = """\
# 过时 API 对照表

审查代码时，如发现以下已废弃的 API，请标记为"不通过"并给出替换建议。

## pandas

| 已废弃 | 替换为 | 废弃版本 | 说明 |
|--------|--------|---------|------|
| `DataFrame.append()` | `pd.concat([df1, df2])` | 1.4.0 | append 在 2.0 中已移除 |
| `DataFrame.swaplevel()` 无参数 | 显式传入 `i, j` 参数 | 1.5.0 | 未来版本不再支持隐式参数 |

## numpy

| 已废弃 | 替换为 | 废弃版本 | 说明 |
|--------|--------|---------|------|
| `np.bool` | `np.bool_` 或 `bool` | 1.20.0 | 内置类型别名已移除 |
| `np.int` | `np.int_` 或 `int` | 1.20.0 | 同上 |
| `np.float` | `np.float64` 或 `float` | 1.20.0 | 同上 |
| `np.object` | `np.object_` 或 `object` | 1.20.0 | 同上 |

> 此表需要持续维护——每当库发布新版本时，检查 Release Notes 中的 Deprecation 部分并更新。
"""

# ---- 写入文件 ----
files = {
    "skills\course-review/README.md": readme,
    "skills\course-review/code-quality.md": code_quality,
    "skills\course-review/content-accuracy.md": content_accuracy,
    "skills\course-review/style-guide.md": style_guide,
    "skills\course-review/outdated-api.md": outdated_api,
}

for path, content in files.items():
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"✅ 已创建 {path}")

print(f"\n拆分完成，共生成 {len(files)} 个文件。")
print("原始的 skills\course-review.md 可以归档或删除。")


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
        max_iters=10,
    )

    agent.set_console_output_enabled(False)

    response = await agent(Msg("user",
        "按照 skills\course-review\README.md 的标准，审查 docs/Python数据分析实战.ipynb",
        "user"))

    print(response.get_text_content())

asyncio.run(main())