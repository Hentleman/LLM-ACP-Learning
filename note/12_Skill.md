# Skill

---

## 1. 背景

当你让AI帮你改代码、改文章时，它能够完成工作，但是总有一些你不满意的点，这是因为AI不知道**你的标准是什么**。

比如你想要审查一份技术文档`docs/Python数据分析实战.ipynb`，可以使用Prompt进行审查。

创建读文档的工具：
```py
#tools\read_file.py

from agentscope.message import TextBlock
from agentscope.tool import ToolResponse

async def read_file(file_path: str) -> ToolResponse:
    """读取指定路径的文件内容。

    Args:
        file_path: 要读取的文件路径

    Returns:
        文件内容的字符串
    """
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    return ToolResponse(content=[TextBlock(type="text", text=content)])
```

进行审查：

```py
#example\12_1_prompt.py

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
```

Agent确实生成了审查报告，但是给出的反馈大多是通用建议~~套话~~，**放到其他任何技术教程上依然成立**，而真正**针对这份文档的内容**并没有被发现。

因为AI使用的是**通用审查标准**，而实际工作中会有**更专业**、**更细分**的要求，是只有你和团队成员才知道的：
1. **代码可执行性**。
2. **内容准确性**。
3. **学习曲线**。
4. **讲解风格**。

自然的改进思路是：**把这些审查标准明确写入Prompt**：
```
请审查 docs/Python数据分析实战.ipynb，按以下标准逐项检查：

## 审查标准
1. 代码可执行性：在干净环境中逐一执行所有代码块，检查是否有遗漏的依赖、
   未定义的变量、路径问题。注意 .ipynb 文件是 JSON 格式，代码在
   cells[*].source 字段中。
2. 内容准确性：核对 API 用法是否与最新文档一致，检查文本描述和代码实现
   是否一致（例如文本说用"众数"填充，代码是否真的用了众数）。
3. 学习曲线：从第一节到最后一节，知识点是否逐步递进，有无跳跃过大的地方。
4. 讲解风格：禁止俏皮话（如"恭喜你解锁了新技能！"），禁止多余的情景描写
  （如"你端着咖啡走进办公室……"），术语首次出现时需有解释。

## 输出格式
逐项给出：通过/不通过 + 具体位置 + 修改建议
```

这样可以解决审查`docs/Python数据分析实战.ipynb`的问题，但当你再审查其他文档时，每次都要：
- **找到这段Prompt**。
- **复制粘贴到新对话**。
- **和同事对齐标准**。
- **记住上次改动**。

> 由于**Prompt是会话级别的**，它只在当前对话中生效。它不是一个可以被存储、被版本管理、被团队共享的独立资源。
> 你需要的是：一套**可复用**的、**基于文件的专业知识模块**。写一次，存在文件系统里，按需加载到Agent的上下文中，而无需每次手动添加。

## 2. 沉淀审查经验

### 2.1 创建独立文件

首先解决找不到的问题。最直接的改进是：**把它保存成一个Markdown文件**，下面使用代码生成文件：
```py
#example\12_2_file.py

review_guide = """\
# 教程审查指南

## 审查标准

### 1. 代码可执行性
- 所有代码块能否在干净环境中顺利执行
- 有没有遗漏的依赖（如用了 openpyxl 但没安装）
- 有没有未定义的变量或路径问题

### 2. 内容准确性
- 技术概念和 API 用法是否与最新文档一致
- 文本描述和代码实现是否一致（说用众数，代码是否真的用了众数）
- 重要术语首次出现时是否有解释

### 3. 学习曲线
- 知识点的编排是否遵循渐进式设计，有无跳跃过大的地方
- 核心概念是否有动手环节——读者先尝试再学原理，而非先听讲解再看示例
- 开篇是否包含前言和课程目标

### 4. 讲解风格

**禁止俏皮话**：不得出现卖弄聪明的俏皮话、网络流行语、段子式表达。课程语气应当平实、专业、直接。

| 不合格 | 合格 |
|-------|------|
| "恭喜你解锁了新技能！🎉" | "到这里，你已经掌握了 X 的基本用法。" |
| "是不是有种开挂的感觉？" | "相比手动处理，这种方式效率明显更高。" |
| "这就像给模型开了天眼" | "这让模型能够访问外部数据源" |

**禁止多余的情景描写**：场景引入要点到即止——一两句话交代背景和问题即可，不要写小说式的铺垫。

| 不合格 | 合格 |
|-------|------|
| "周一早上九点，你端着咖啡走进办公室，阳光透过百叶窗洒在工位上……" | "主管给了你一份销售数据，要求本周完成分析报告。" |

**判断标准**：如果删掉某段描写后，读者对技术内容的理解不受任何影响，那这段描写就是多余的。

## 输出格式

每项检查给出：
- 状态：通过 / 不通过 / 需人工复核
- 位置：章节名 + 单元格编号
- 说明：具体问题描述和修改建议
"""

with open("skills\course-review.md", "w", encoding="utf-8") as f:
    f.write(review_guide)

print("已创建 skills\course-review.md")
```

使用Markdown进行审查：
```py
#example\12_2_file.py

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
        "按照 skills\course_review.md 的标准，审查 docs/Python数据分析实战.ipynb",
        "user"))

    print(response.get_text_content())

asyncio.run(main())
```

现在问题解决了一部分：文件有了固定位置，不会再丢失；也可以与团队成员共享同一份文件。

### 2.2 知识库目录

当审查标准不断扩充，需要向`course_review.md`中添加更多细节。如果将所有内容全部写进文件，会导致文件过大，难以维护。

更好的做法是：**保持主文件精简，详细内容拆到子文件中**。

```
course-review/
├── README.md            # 审查流程概述（入口）
├── code-quality.md      # 代码可执行性的详细检查项
├── content-accuracy.md  # 事实准确性的详细检查项
├── style-guide.md       # 讲解风格的正例和反例
└── outdated-api.md      # pandas/numpy 过时 API 对照表
```

`README.md`只保留审查流程和方向，具体的检查项、风格要求、API对照表等各自独立成一个文件。
> `README.me`起到总结和目录的作用。

使用代码创建知识库：

```py
#example\12_3_knowledge_base.py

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
```

> 调用方式不变，只需要修改提示词中的文件路径。

### 2.3 分段检查

在审查长文档时，可能会超出上下文限制；而且还会导致**模型处理能力下降（Lost in the Middle）**。此时可以对文档进行分段。

#### 2.3.1. **提取目录结构**：

创建脚本，提取所有Markdown标题：

```py
#example\12_4_segment.py

os.makedirs("skills/course-review/scripts", exist_ok=True)

extract_toc_code = '''\
import json
import sys

def extract_toc(notebook_path):
    """从 Jupyter Notebook 中提取所有 Markdown 标题，生成带单元格编号的目录。"""
    # .ipynb 本质是 JSON 文件，cells 数组包含所有单元格
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    toc = []
    for i, cell in enumerate(nb['cells']):
        # 只关注 Markdown 单元格，跳过代码和输出
        if cell['cell_type'] == 'markdown':
            # cell['source'] 是行列表，拼接后按行扫描标题
            source = ''.join(cell['source'])
            for line in source.split('\\n'):
                if line.startswith('#'):
                    # 记录单元格编号，方便后续定位
                    toc.append(f"[Cell {i}] {line}")
    return '\\n'.join(toc)

if __name__ == '__main__':
    print(extract_toc(sys.argv[1]))
'''

with open("skills/course-review/scripts/extract_toc.py", "w", encoding="utf-8") as f:
    f.write(extract_toc_code)

print("已创建 skills/course-review/scripts/extract_toc.py")

import subprocess
result = subprocess.run(
    ["python", "skills/course-review/scripts/extract_toc.py", "docs/Python数据分析实战.ipynb"],
    capture_output=True, text=True
)
print(result.stdout)
```

这样Agent就能先看到完整的章节结构，再决定从哪里开始细读。

> Markdown格式更容易用文本工具检索和编辑，可以使用工具将其他文件转换为markdown，再进行操作。

### 2.4 按需加载

如果每次把知识库都传给Agent，会导致上下文过长，影响回答质量和成本。

因此在`README.md`中仅保存概要信息，并提供Markdown链接指向保存了详细内容的子文件。

这样的结构天然支持按需加载——Agent拿到`README.md`后，可以根据检查的方向，读取对应的子文件。这样Agent就不需要再一开始就加载所有内容。

### 2.5 总结

回顾一下之前的学习：
![总结](./resources/12_1.png)

| 改造前（一次性 Prompt） | 改造后（知识库目录） |
|----------------------|------------------|
| 散落在聊天记录里 | 存在固定位置，可版本管理 |
| 所有内容混在一起 | 主文件精简，详细内容拆分 |
| Notebook 太长会截断 | 先提取目录，按章节逐段检查 |
| 每次都要塞全部内容 | 按需加载，避免上下文拥挤 |
| 一个人写，标准不统一 | 团队共享同一份文件，可协作迭代 |

现在`skills\course-review`是一套**可复用、可维护、可团队协作的专家知识库**。

> 仍需手动告诉Agent读哪个文件，按什么流程检查。

## 3. Agent Skills

### 3.1 概念

上面我们完成了一个专家知识库，把知识固定下来，不在每次重复，这就是一个**Skill**。

**Skill是扩展Agent能力的模块化功能单元**。每个Skill把指令、元数据和可选资源打包在一起，Agent在遇到匹配的任务时**自动调用**。

下面对构建好的知识库进行改造`CourseReviewSkill`：
```
course-review/
├── SKILL.md                # 主指令（入口）
├── code-quality.md         # 代码可执行性的详细检查项
├── content-accuracy.md     # 事实准确性的详细检查项
├── style-guide.md          # 讲解风格的正例和反例
├── outdated-api.md         # 过时 API 对照表
└── scripts/
    └── extract_toc.py      # 提取 Notebook 目录
```

其中`SKILL.md`是`README.md`的升级版，入口文件从`README.md`改为`SKILL.md`，同时补充了更细化的工作流程步骤和审查中应避免的反模式。

```py
# CourseReviewSkill

## 审查流程
1. 提取 Notebook 目录结构，了解整体章节编排
2. 按章节逐段检查，对照以下方向：
   - 代码可执行性（详见 [code-quality.md](code-quality.md)）
   - 内容准确性（详见 [content-accuracy.md](content-accuracy.md)）
   - 讲解风格（详见 [style-guide.md](style-guide.md)）
   - 过时 API（详见 [outdated-api.md](outdated-api.md)）
3. 汇总审查结果，按输出格式生成报告

## 反模式清单
- ❌ 不要修改代码中的变量名、API版本号
- ❌ 不要跳过任何一项检查
- ❌ 不要在审核过程中引入新的技术概念

## 输出格式
每项检查给出：通过/不通过/需人工复核 + 位置 + 修改建议
```

这里改动了两点：
1. 审查流程从简要的3步，细化为更有操作性的步骤，且附带了链接——**渐进式披露**：执行到对应步骤时，才会读取链接背后的文档，既不浪费上下文窗口，也不会遗漏细节。
2. 增加了反模式清单——在后续使用中沉淀下来的经验。

这样设计的好处：
- **不再重复交代**。
- **不会污染无关任务**。
- **不会撑爆上下文**。

### 3.2 Skill的结构

Skill要解决两个问题：
- **让Agent快速判断要不要用**。
- **告诉Agent具体怎么做**。

`SKILL.md`由此而生，它就两部分组成：
- YAML frontmatter解决第一个问题。
- Markdown body解决第二个问题。

```
---
name: course-review
description: |
  审查课程内容的技术准确性、代码正确性和教学质量。当用户要求审查、审计或评估现有的课程或培训材料时使用此技能。
---

# 课程审查技能

## 快速开始
1. 运行代码验证：`python scripts/validate_code.py`
2. 对照 [CHECKLIST.md](CHECKLIST.md) 检查术语
...
```

`---`包裹的部分是YAML frontmatter。Agent可以在使用之前就读到这里的信息。

`name`:Skill的唯一标识。用户可以通过`skills\course-review`调用它。
`description`：这是Skill能否被正确触发的关键。一个好的description需要回答两个问题：
1. **功能描述**：这个Skill做什么。
2. **触发条件**：什么时候触发它。

![SKILL.md结构](./resources/12_2.png)

> 使用Skill中的脚本可以直接执行代码，给出确定的结果，而不是让模型去推测。**让模型做它擅长的事（理解、推理、生成），让脚本做它擅长的事（执行、验证、计算）。**

### 3.3 编写高质量的Skill

写好一个Skill本质上要走完五步：判断值不值得做 → 提取该写什么 → 写好指令 → 配好工具 → 验证和迭代。每一步解决一个不同的问题，跳过任何一步都会在后面埋雷。

![编写高质量Skill](./resources/12_3.png)

#### 判断值不值得做

先问自己三个问题：

- **这个任务有专家直觉吗？**：寻找哪些专家依靠直觉能做对，但新手通常漏掉边界条件的环节。
- **这个任务足够复杂吗？**：能在3步以内通过GUI完成的操作，严禁封装为Skill。
- **这个任务会反复执行吗？**：Skill的价值在于复用。不需要复用的任务无需封装为Skill。

三个问题都回答“是”，才值得封装。

#### 提取该写什么

真正有价值的是**专家知道但很难说清楚的隐性知识**，需要将它显性化：
- 提取专家的**决策树**而非单纯的步骤。
- 注入**反模式检查**。

提取出知识后，可以通过两种高效的方式呈现给模型：
- **Templete模式：标准化输出格式**
    如果任务需要标准化的输出，直接在Skill中提供给输出模板。
- **Examples模式：用示例代替描述**
    当很难用文字精确描述期望的风格和细节程度时，一个好的input/output示例比一页文字描述更有效。

> 两种模式可以组合使用，Template控制结构，Example控制风格。

#### 写好指令

- **简洁**：每句话都要值得token成本。只提供模型**真正需要的信息**。
- **自由度匹配**：约束程度要匹配任务风险。不同的任务需要不同程度的指令精确度。
- **渐进式披露**：主文件保持精简，详情按需加载。**保持扁平结构，避免深层嵌套**。
- **配好工具**：脚本的**输出质量**直接决定了Agent能否用好它。先看工作流设计，再看工具本身怎么写：
    - **设计可追踪的工作流**：复杂任务需要清晰的工作流，为Agent提供一个可追踪的CheckList，能显著提高执行的可靠性。
    - **反馈循环模式**：对于需要验证的任务，建立“运行 → 检查 → 修复 → 重复”的反馈循环，这种模式给了Agent自我纠正的机会，而不是一次做完就结束。
    - **高风险操作先验证计划再执行**：对于高风险操作，希望Agent**在执行之前就验证计划**，**错误在执行前就被拦截**。
    ![反馈循环模式](./resources/12_4.png)
    - **编写AI友好的脚本**：
        - **结构化的反馈**：输出JSON等结构化数据。
        - **错误信息包含修复线索**：要告诉Agent错误的原因。
        - **优雅降级而非崩溃**：出现错误要提供默认值并继续，而不是直接崩溃。
        - **幂等与安全**：工具应支持重复执行而不产生副作用。

        ![AI友好脚本四原则](./resources/12_5.png)

#### 验证和迭代

最有效的方式是**与AI协作开发**。

**双Agent模式**：
- **Agent A（设计者）**：帮助设计和精炼Skill的指令。
- **Agent B（使用者）**：在真实任务中测试Skill。

开发流程：

1. **检录评测基线**：先让Agent A不使用Skill完成一次真实任务。记录失败场景并挑选3个典型作为评测用例。**现有评测，再写Skill**。
2. **提取Skill**：让Agent A总结哪些信息是反复提供的，整理成Skill的初稿。
3. **测试迭代**：让Agent B加载这个Skill，执行第一步中的评测用例，对比输出改进了哪些以及待解决的问题，把观察结果待会Agent A改进Skill，重复知道Agent B能稳定通过所有评测用例。

> 这种“评测-改进-验证”循环是打磨Skill最有效的方式。

![Skill开发流程](./resources/12_6.png)

## 4. 让Agent使用和生成Skill

### 4.1 在AgentScope中加载Skill

`AgentScope`框架已经内置了对Skill目录结构的支持，使用`Toolkit`类的`register_agent_skill`方法可以直接读取Skill目录，自动解析元数据并生成Agent可用的提示。

> 入口文件名为SKILL.md，且文件顶部必须包含`name`和`description`。

0. **先将`README.md`升级为`SKILL.md`**：
```py
#example\12_5_load_skill.py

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

with open("course-review/SKILL.md", "w", encoding="utf-8") as f:
    f.write(frontmatter + original_content)

# 删除旧的入口文件
os.remove("skills/course-review/README.md")

print("已将 README.md 升级为 SKILL.md（含 YAML frontmatter）")
```

1. **注册Skill并查看生成的Prompt**

```py
#example\12_5_load_skill.py

from agentscope.tool import Toolkit
from tools.read_file import read_file

# 1. 注册工具函数（复用 1.1 节定义的 read_file）
toolkit = Toolkit()
toolkit.register_tool_function(read_file)

# 2. 注册 Skill：传入包含 SKILL.md 的目录路径
toolkit.register_agent_skill("course-review")

# 3. 查看框架为 Agent 生成的 Skill 提示
print(toolkit.get_agent_skill_prompt())
```

框架会自动读取`SKILL.md`的YAML frontmatter，生成一段精炼的提示。告诉Agent在需要的时候读取这个SKILL.md，而不是直接把整个文件塞到system prompt里面。

2. **集成到ReActAgent并执行审查**

```py
#example\12_5_load_skill.py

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

# 审查转 Markdown 文件，体积更小、响应更快
response = asyncio.run(reviewer(Msg("user", "审查 docs/Python数据分析实战.md", "user")))
print(response.get_text_content())
```

![AgentScope Skill加载与执行](./resources/12_7.png)

> AgentScope的Skill机制完整文档[Task Agent Skill](https://doc.agentscope.io/tutorial/task_agent_skill.html)，包含更多注册方式和高级用法。


### 4.2 让Agent自动生成Skill

使用`skill-creater` 这个Skill可以让Agent自动创建Skill。

加载skill-creator并生成新的Skill：

```py
#example\12_6_create_skill.py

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
```

> 生成的Skill一定要配合“双Agent”评测流程验证。

### 4.3 Skill市场

在Coding Agent生态中，已经形成了成熟的Skill共享平台。

**发现Skill**

可以使用`skills find`命令按关键词搜索相关的Skill。

```shell
# 按关键词搜索
npx skills find {keyword}

# 输出示例：
# Install with npx skills add <owner/repo@skill>
#
# vercel-labs/agent-skills@typescript-best-practices
# https://github.com/vercel-labs/agent-skills/tree/main/skills/typescript-best-practices
#
# acme/skills@typescript-linter
# https://github.com/acme/skills/tree/main/typescript-linter
```

**安装和使用**

```shell
# 安装特定 Skill
#               GitHub仓库名称          选装Skill：仓库中可能包含多个Skill，可以选择性安装
npx skills add vercel-labs/agent-skills --skill vercel-react-best-practices

# 更新所有已安装的 Skill
npx skills update
```

**社区Skill与自建Skill的分工**

| 场景 | 推荐方式 |
|------|---------|
| 通用技术最佳实践（React 性能优化、代码规范） | 社区 Skill |
| 成熟的行业标准流程（安全审计、SEO 优化） | 社区 Skill |
| 企业内部业务流程和质量标准 | 自建 Skill |
| 团队特有的代码规范和架构约定 | 自建 Skill |
| 领域专家的隐性知识（如本章的课程审核 Skill） | 自建 Skill |

两者并不互斥：社区 Skill 覆盖通用技术能力，自建 Skill 封装业务特有的专家知识，组合使用效果最好。

**使用时的注意事项**：

- **避免Skill过多**：安装过多Skill会导致system prompt过大，稀释核心指令和注意力权重。
- **注意版本匹配**：Skill依赖的工具或框架更新后，Skill中的命令和路径可能过时。
- **合理预期**：Skill提升的是下限，而非上限。

## 5. Skill与团队

### 5.1 问题

当把一个Skill推广给一个团队使用时，可能会出现一些问题：

- **版本混乱**。
- **误修改**。
- **知识断档**。

> 这些问题都有一个特点：这个Skill作为一个人的作品运转良好，但没有为团队协作设计。

### 5.2 解决方案

面对上述问题，直接的解决方案有：

- **统一存放位置**：但每个人都能修改文件，一个人的修改可能影响整个团队的工作结果。
- **发一份使用说明文档**：但文档和Skill分离，Skill迭代后，文档可能会过时。
- **由自己负责所有修改**：自己要负责整个团队的需求，会导致效率的下降，且非专家可能没有能力做出正确判断。

> Skill的真正价值是作为**能力放大器**。

![Skill的能力放大器效应](./resources/12_8.png)

### 5.3 领域团队所有权

**领域团队所有权**的核心思想是：最有肚量能力的团队，拥有并维护该领域的Skill。

**新的分工模式**：

| 角色 | 职责 |
|------|------|
| **专家 (Expert)** | 定义标准、封装 Skill、审核变更 |
| **团队成员 (Member)** | 调用 Skill、反馈问题、提交改进建议 |

这种分工的价值不在于"谁写谁用"的简单分配，而在于规模化复制：专家的时间有限，但 Skill 可以被无限次调用。专家从"亲自执行每一次审核"转变为"维护审核标准"，其影响力从线性增长变为指数增长。

编写高质量Skill通常需要业务专家和技术人员的协作：

| 角色 | 职责 |
|------|------|
| **业务专家 (SOP Owner)** | 制定流程标准与边界条件 |
| **技术人员 (Agent Architect)** | Prompt 结构调优与工具挂载 |

协作流程：
1. 业务专家用自然语言描述“一个优秀的审核员会怎么做”。
2. 技术人员将其转化为结构化的Skill格式。
3. 双方共同测试、迭代、根据Agent实际产出调整指令。

为了在Skill中明确所有权信息，可以在YAML frontmatter中添加管理元数据：

```yaml
---
name: course-review
description: 
  审核课程内容的质量和结构完整性。
  当用户要求检查、审核或评估课程材料时触发。
owner: 教学设计团队
maintainers:
  - zhang-wei        # 课程质量负责人
  - li-na            # 资深教学设计师
version: 2.1.0
last-reviewed: 2026-01-15
---
```

> 可以使用GitHub管理Skill仓库，自动化审核权限。

### 5.4 Skill-as-Code：用工程方法管理Skill资产

团队可以使用管理代码的方法对Skill进行迭代，如version control、code review、DI/CD，这些软件工程的成熟实践同样适用于Skill。

**Skills-as-Code 生命周期**

1. **本地迭代**：维护者在本地修改Skill，用几个代表性案例快速验证效果。
2. **PR/Review**：提交Pull Request。由团队其他成员（尤其是业务专家）审查变更。
3. **CI评测**：自动化流水线运行评测用例，确保修改没有引入回归问题。
4. **部署上线**：合并到主分支后，所有使用该Skill的Agent自动获取最新版本。
5. **反馈收集**：跟踪线上使用情况，收集用户反馈，识别需要改进的地方。

![Skill-as-Code 生命周期](./resources/12_9.png)

**废弃与清理**

Skill不是写完就永久有效的。需要定期审查一次，按标准决定处置方式：
- 过去一段时间未被调用：考虑归档
- 对应的业务流程已取消：立即删除
- 与其他Skill功能重叠：合并精简

**核心度量指标**

| 指标 | 定义 | 意义 |
|------|------|------|
| **复用率** | Skill 被不同团队成员调用的频次 | 只有被反复调用的 Skill 才是有效资产 |
| **交付标准一致性** | 新手使用 Skill 后的产出质量 vs 专家基线 | 衡量 Skill 是否真正传递了专家能力 |

这两个指标帮助你判断一个 Skill 是否值得继续投入维护。如果复用率低，说明这个 Skill 解决的不是高频问题；如果交付标准一致性低，说明 Skill 的指令还不够清晰，需要继续迭代。

### 5.5 落地路径

想要推广Skill的使用，直接全员铺开几乎必然失败。可以使用“种子Skill”策略：

1. **选一个3-5人的先锋队**。
2. **聚焦一个高价值痛点**。
3. **跑通完整闭环**。
4. **用结果说服其余团队**。

随着Skill数量和使用范围扩大，治理机制也需要相应演进：

| 维度 | 试点期 | 推广期 |
|------|--------|--------|
| **谁写** | 技术骨干 + 业务专家 | 任何团队成员可提交 |
| **谁审** | 同行 Code Review | 专门的 Skill 审核组 |
| **谁批准** | 团队负责人 | 领域知识工程师 |

试点期的重点是验证模式可行、积累最佳实践；推广期的重点是降低参与门槛、建立标准化流程。从试点到推广的标志是：种子团队能用数据证明 Skill 带来了可量化的价值提升。

引入 Skill 的初期（通常 1-3 个月），整体效率可能不升反降。这是正常的——学习 Skill 编写规范、调试 Agent 行为、建立评测体系都需要时间。关键是让管理层对此有预期，用试点期的数据建立信心，而不是在第一个月就下结论。

> 当Agent调用Skill产出代码或文档时，**Merge即负责**，点下合并按钮的人，对最终产出负责。