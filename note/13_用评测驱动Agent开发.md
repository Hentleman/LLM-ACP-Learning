# 用评测驱动Agent开发

---

## 1. 背景

在之前的过程中，往往是通过感觉来判断Agent生成结果的质量，但感觉因人而异，没有一个客观、可量化的指标。凭感觉判断会有很大缺陷：

- **难以量化**：无法知道这次改进比上次好多少。
- **缺乏标准**：不同的测试者、不同时间点，评测的结果都可能不同。
- **无法复现**：无法系统性回归测试，确保新的改动没有破坏原有的表现。

> 这是因为大模型的生成过程是概率性的，且缺乏自检机制，任何微小的改动都可能产生蝴蝶效应。

当凭感觉调试行不通，那就建立一套系统性的评测框架，用数据来驱动开发。这就是**评测驱动开发（Evaluation-Driven Development）**，它将评测从开发流程的末端提升到了决定方向的核心位置。

这一理念基于三个环环相扣的原则：

- 评测决定了产品能力的上限。
- 能被度量的才能被有效改进。
- 度量反馈越快、越准，改进的效率和效果就越高。

## 2. 两种评测方法

### 2.1 端到端评测

**端到端评测（End-to-End Evaluation）** 关注的是系统的最终输出。

#### 2.1.1 迭代式建立评估标准

对于复杂的Agent系统，不可能在一开始就预设所有完美的评测指标。正确做法是拥抱迭代，评测很重要，但更重要的是尽快开始：

1. **快速构建**：先搭建一个最小可用版本。
2. **观察问题**：在真实场景中运行，观察在那些地方会犯错。
3. **总结关键**：从错误中归纳当前阶段最需要优先评测的关键点，并转化为评测指标。

这个循环不断重读，评测体系会随着Agent的进化而愈发完善和精准:

![迭代式建立评估标准](./resources/13_1.png)

#### 2.1.2 设计评估指标

一个全面的评测体系，需要同时包含客观指标和主观指标。

| 类型 | 描述 | “课程写作 Agent”案例 |
| :--- | :--- | :--- |
| **客观指标** | 可以通过代码规则直接判断，结果确定。 | • **代码可执行性**：生成的代码片段能否用 Python 解释器成功运行？<br>• **格式检查**：是否包含了“痛点案例”、“解决方案”、“总结”等所有必需的章节？<br>• **字数限制**：每章节的篇幅是否在 300-500 字之间？ |
| **主观指标** | 涉及语义、逻辑和质量，通常需要更强的智能来评判。 | • **内容准确性**：对技术概念的解释是否存在事实错误？<br>• **教学有效性**：引入的案例是否能激发学习兴趣？解释是否由浅入深？<br>• **语言风格**：是否符合“严谨、精确、冷静”的课程设定？ |

**关键在于，评测指标必须由团队中最资深的业务专家来主导制定**。

如果先搭建好Agent的初版，再去找业务专家提取知识，往往会导致效率低下：

- **专家缺乏参与动力**。
- **知识转译损耗**。
- **反馈周期长**。

正确做法是从一开始就让专家成为评测体系的设计者，技术团队扮演促进者的角色：

1. **用业务目标动员参与**：让专家看到直接关系到它们关心的业务成果。
2. **提供结构化工具降低参与门槛**：技术团队的价值在于提供脚手架。
    - **评测指标工作坊**：组织专家进行结构化对话，使用问题引导。
    - **评分量表模板**：提供填空模板让专家填写而不是从零开始描述。
    - **案例标注工具**：让专家直接在真实的Agent输出上标注“哪里好、哪里不好”，再反向提炼规则。
3. **建立持续协作机制**：评测标准要随着Agent能力和业务需求演进，专家看数据、技术团队调系统，双方共同决策下一步优化。

#### 2.1.3 提升主观评估的稳定性

定好指标后，下一步就是如何执行评测，有两种选择：

- **人工评测**：由人类专家依据评测标准打分。这是最可靠的标准，尤其在项目初期，能校准好与坏的定义。缺点是成本高、速度慢，难以大规模、高频率地进行。
- **大模型自动评测**：引导或训练另一个大模型，让它扮演评测专家地角色，根据定义的指标和评分细则，自动进行打分。
> **大模型评测本身可能存在偏见。**
> - **风格偏见**：偏爱某种风格。
> - **长度偏见**：倾向于认为更长的、更详细的解释更好。
> - **谄媚偏见**：一些模型倾向于给出正面评价，避免冲突，导致难以发现真正的问题。
> - **位置偏见**：模型更倾向于选择开头或写为的选项。
> 
> 最佳实践是：**在项目初期使用人类专家评测，建立一套高质量的测试集，然后使用这个测试集来校准评测大模型**。

### 2.2 白盒化评测

当Agent的流程变得复杂，端到端评测的弊端就会显现。如：你的课程协作Agent有概念解释组件和代码生成组件，如果最后得分不高，很难判断是哪一个组件出了问题。

**白盒化评测（White-box Evaluation）** 主张深入系统内部，**为关键组件单独设计一套评测体系**。白盒化评测的核心优势在于：
- **清晰信号**：提供无干扰的改进信号，可以聚焦于真正的瓶颈。
- **快速迭代**：只需要测试单个组件，无需运行整个复杂流程，大大缩短验证周期。
- **精准优化**：效果可以被精准度量，让决策有据可依。

## 3. 评测框架

你可以自己构建评测工作流，也可以使用成熟的评测框架。如`AgentScope`、`RAGAS`、`DeepEval`等。

### 3.1 AgentScope评测框架

先使用最小代码跑通端到端评测示例，了解以下模块：

- **agentscope.evaluate**：`Task`（任务定义），`MetricBase/MetricResult/MetricType`（自定义指标），`SolutionOutput`（解的统一表示）。
- **pydantic**：用于定义结构化输出的模型，让模型输出可解析的数值，提升评测稳定性。
- **agentscope.init（可选）**：用于开启追踪（Tracing），把运行轨迹发送到Studio或OTLP兼容后端。

下面的示例演示“撰写pandas数据分析课程的课书草稿”，并对草稿进行可编程的客观打分。要点：

- 结构化输出（`title/learning_objectives/code_example/quiz`），提升评测稳定性。
- 颗粒度主观细分（LLM-as-Judge）：按照1-5分评测五个维度——语言表达清晰度/歧义性、是否有事实错误、前后表达一致性、表达冗余度（冗余越少分越高）、易读性；使用结构化输出稳定评分。
- Tracing（可选）：设置 `AGENTSCOPE_STUDIO_URL`（连接 AgentScope Studio）或 `OTEL_TRACING_URL`（连接任意 OTLP 兼容后端）即可自动开启追踪；未设置时示例照常运行。

![评测流程](./resources/13_2.png)

```py
#example\13_1_agentscope_evaluate.py

import asyncio
import copy
import json
import os
from pydantic import BaseModel, Field
from typing import List, Optional, Dict

from agentscope.message import Msg
from agentscope.agent import ReActAgent
from agentscope.model import OpenAIChatModel
from agentscope.formatter import DeepSeekChatFormatter
from agentscope.evaluate import (
    Task,
    MetricBase,
    MetricResult,
    MetricType,
    SolutionOutput,
)

from mylib.load_config import load_key
load_key()

# （可选）开启追踪：优先连接 Studio；否则连接任意 OTLP 兼容后端
# studio_url = os.getenv("AGENTSCOPE_STUDIO_URL")
# otel_url = os.getenv("OTEL_TRACING_URL")
# if studio_url:
#     agentscope.init(studio_url=studio_url)
# elif otel_url:
#     agentscope.init(tracing_url=otel_url)



# 1) 定义一个最小基准（两节课写作任务）
COURSE_BENCHMARK = [
    {
        "id": "pandas_intro",
        "prompt": (
            "请用简洁中文写一个 pandas DataFrame 入门课节草稿。输出必须包含结构化字段：\n"
            "- title: 课程标题；\n"
            "- learning_objectives (3-5 条，每条不超过 25 字)；\n"
            "- lesson_content: 至少 180 字的课程正文，包含开场引导、核心概念解释、逐步示例讲解和课堂小结；\n"
            "- code_example: 包含注释的最小可运行 pandas 代码（展示 import pandas as pd 和 read_csv 或 DataFrame 创建以及 head() 使用示例）；\n"
            "- quiz: 一道带选项的单选题，选项不少于 4 个，并标记正确答案。\n"
            "lesson_content 应强调新手常见误区，并与代码示例呼应。"
        ),
        "tags": {"topic": "intro", "min_objectives": 3},
    },
    {
        "id": "pandas_groupby",
        "prompt": (
            "请用简洁中文写一个 pandas groupby 与聚合课节草稿。输出必须包含结构化字段：\n"
            "- title: 课程标题；\n"
            "- learning_objectives (3-5 条，每条不超过 25 字)；\n"
            "- lesson_content: 至少 200 字的课程正文，先解释 groupby 思路，再用真实业务背景拆解聚合步骤，包含 agg 与 describe 差异，并加入常见错误提示；\n"
            "- code_example: 包含注释的最小可运行 pandas 代码，至少展示一次 groupby 与一次 agg 或 describe；\n"
            "- quiz: 一道带选项的单选题，选项不少于 4 个，并标记正确答案。\n"
            "lesson_content 应提供逐步操作讲解和拓展思考。"
        ),
        "tags": {"topic": "groupby", "min_objectives": 3},
    },
]


# 2) 定义结构化输出模型
class CourseDraft(BaseModel):
    title: str = Field(description="课节标题")
    learning_objectives: List[str] = Field(description="学习目标（3-5 条）")
    lesson_content: str = Field(description="课程正文，至少 180 字的详细草稿")
    code_example: str = Field(description="最小可运行的 pandas 代码示例")
    quiz: str = Field(description="一道选择题（简短）")


# 3) 定义五维度 LLM 评分结构与指标
class EvalScore(BaseModel):
    clarity: int = Field(description="语言表达清晰度/歧义性，1-5（高=更清晰）")
    factual_correctness: int = Field(description="事实正确性，1-5（高=更正确）")
    consistency: int = Field(description="前后表达一致性，1-5（高=更一致）")
    redundancy: int = Field(description="表达冗余度，1-5（高=更简洁）")
    readability: int = Field(description="易读性，1-5（高=更易读）")
    overall: Optional[float] = Field(default=None, description="可选，总分 0-1")
    feedback: str = Field(description="一句话改进建议")


class LLMEvalMetric(MetricBase):
    def __init__(self, eval_agent: ReActAgent, axis_weights: Optional[Dict[str, float]] = None):
        super().__init__(
            name="llm_eval_course_draft",
            metric_type=MetricType.NUMERICAL,
            description="LLM-as-Judge for five axes",
            categories=[],
        )
        self.eval_agent = eval_agent
        self.axis_weights = axis_weights or {
            "clarity": 1.0,
            "factual_correctness": 1.0,
            "consistency": 1.0,
            "redundancy": 1.0,
            "readability": 1.0,
        }
        # Take a snapshot of the evaluator's pristine state so every call starts clean.
        self._initial_state = copy.deepcopy(self.eval_agent.state_dict())

    async def __call__(self, solution: SolutionOutput) -> MetricResult:
        # Reset evaluator state before scoring to avoid cross-task contamination.
        try:
            self.eval_agent.load_state_dict(copy.deepcopy(self._initial_state))
        except Exception as exc:  # pragma: no cover - defensive
            return MetricResult(
                name=self.name,
                result=0.0,
                message=f"failed to reset evaluator state: {exc}",
            )

        draft = solution.output or {}
        # 提供明确评分标准，要求严格结构化输出
        prompt = (
            "请作为教育内容评审，对以下课节草稿按 1-5 分评测五个维度，并给出一句话改进建议。\n"
            "评分维度：\n"
            "1) clarity: 语言表达清晰度/歧义性（更清晰得分更高）；\n"
            "2) factual_correctness: 是否有事实错误（更正确得分更高）；\n"
            "3) consistency: 前后表达一致性（更一致得分更高）；\n"
            "4) redundancy: 表达冗余度（冗余越少得分越高）；\n"
            "5) readability: 易读性（更易读得分更高）。\n"
            "评分参考：5 分仅限几乎无需修改的卓越稿件；4 分代表优秀但仍需轻微调整；3 分表示基本合格但存在明显问题；2 分或以下意味着需要大幅修改。若 lesson_content 字数不足 180、缺少逐步讲解或未覆盖常见误区，请将 clarity 与 readability 的评分上限设为 3 分，并在反馈中说明。\n"
            "检查要点：学习目标数量是否符合要求、lesson_content 是否包含引入→概念→示例→总结且与代码呼应、代码示例是否可运行并附注释、测验是否明确标注正确答案。\n"
            "只输出结构化字段：clarity、factual_correctness、consistency、redundancy、readability、overall(可选)、feedback。\n\n"
            f"标题: {draft.get('title','')}\n"
            f"学习目标: {draft.get('learning_objectives', [])}\n"
            f"正文:\n{draft.get('lesson_content','')}\n\n"
            f"代码示例:\n{draft.get('code_example','')}\n"
            f"测验: {draft.get('quiz','')}\n"
        )

        try:
            res = await self.eval_agent(
                Msg("user", prompt, role="user"),
                structured_model=EvalScore,
            )
        except Exception as exc:
            return MetricResult(
                name=self.name,
                result=0.0,
                message=f"evaluator call failed: {exc}",
            )

        s = res.metadata or {}
        if not isinstance(s, dict):
            return MetricResult(
                name=self.name,
                result=0.0,
                message=f"invalid evaluator metadata type: {type(s).__name__}",
            )

        axes = ["clarity", "factual_correctness", "consistency", "redundancy", "readability"]

        def norm(v: int) -> float:
            return max(0.0, min(1.0, (float(v) - 1.0) / 4.0))

        def _coerce(axis: str) -> int:
            if axis not in s:
                return 1
            return int(s[axis])

        try:
            # Coerce scores to integers, defaulting to baseline when missing.
            values = {axis: _coerce(axis) for axis in axes}
        except Exception as exc:
            return MetricResult(
                name=self.name,
                result=0.0,
                message=f"invalid evaluator payload: {exc}",
            )

        weighted = sum(self.axis_weights[axis] * norm(values.get(axis, 1)) for axis in axes)
        denom = sum(self.axis_weights.values()) or 1.0
        score = weighted / denom

        msg = (
            f"clarity={values.get('clarity')} | factual={values.get('factual_correctness')} | "
            f"consistency={values.get('consistency')} | redundancy={values.get('redundancy')} | "
            f"readability={values.get('readability')} | feedback={s.get('feedback','')}"
        )
        return MetricResult(name=self.name, result=score, message=msg)


# 4) 组装成 Task 列表
def build_tasks() -> list[Task]:
    tasks: list[Task] = []
    for item in COURSE_BENCHMARK:
        tasks.append(
            Task(
                id=item["id"],
                input=item["prompt"],
                ground_truth=1.0,  # 期望全部通过客观检查
                tags=item["tags"],
                metrics=[],  # 稍后注入 LLM 评分指标
                metadata={},
            )
        )
    return tasks


# 5) 创建一个最小智能体（真实 DashScope API 调用）
agent = ReActAgent(
    name="Friday",
    sys_prompt=(
        "你是一名教育课程作者，专注于 pandas 数据分析。请用简洁中文撰写课节草稿，"
        "严格输出结构化字段：title、learning_objectives(list[str])、lesson_content(str)、code_example(str)、quiz(str)。"
        "lesson_content 至少 180 字，包含引入、概念讲解、逐步示例、常见错误提醒与总结。"
    ),
    model=OpenAIChatModel(
            model_name="deepseek-v4-flash",
            api_key=os.environ.get("API_KEY"),
            client_kwargs={"base_url" : "https://api.deepseek.com"},
            generate_kwargs={"extra_body":{"thinking":{"type":"disabled"}}},
            reasoning_effort=None,
            stream=False
        ),
    formatter=DeepSeekChatFormatter(),
    enable_meta_tool=False,
)

# 5.1) 评审智能体（与生成可复用同一模型）
evaluator = ReActAgent(
    name="Evaluator",
    sys_prompt=(
        "你是一名严格的教育内容评审，按照评分标准输出结构化分数（1-5）和一句话建议，"
        "不要输出除结构化以外的任何内容。"
    ),
    model=OpenAIChatModel(
            model_name="deepseek-v4-flash",
            api_key=os.environ.get("API_KEY"),
            client_kwargs={"base_url" : "https://api.deepseek.com"},
            generate_kwargs={"extra_body":{"thinking":{"type":"disabled"}}},
            stream=False
        ),
    formatter=DeepSeekChatFormatter(),
    enable_meta_tool=False,
)


# 6) 最小评测循环
async def run_minimal_eval() -> None:
    tasks = build_tasks()
    # 注入五维度 LLM 评分指标
    metric = LLMEvalMetric(eval_agent=evaluator)
    for t in tasks:
        t.metrics = [metric]
    scores = []
    for task in tasks:
        res = await agent(
            Msg("user", task.input, role="user"),
            structured_model=CourseDraft,
        )
        draft = {
            "title": res.metadata.get("title"),
            "learning_objectives": res.metadata.get("learning_objectives"),
            "lesson_content": res.metadata.get("lesson_content"),
            "code_example": res.metadata.get("code_example"),
            "quiz": res.metadata.get("quiz"),
        }
        print(
            f"\n[{task.id}] Draft Content:\n"
            f"{json.dumps(draft, ensure_ascii=False, indent=2)}"
        )

        solution = SolutionOutput(success=True, output=draft, trajectory=[])
        metric_res = await task.metrics[0](solution)
        scores.append(metric_res.result)
        print(f"[{task.id}] score={metric_res.result:.2f} ({metric_res.message})")

    avg = sum(scores) / len(scores) if scores else 0.0
    print(f"\nAverage score: {avg:.2f}")

asyncio.run(run_minimal_eval())
```

### 3.2 评测Agent Skill

上述的评测框架也适用于Skill，Skill有两个特有的验证维度：

- **触发是否正确**：在且仅在需要的时候触发。
- **过程是否符合SOP**：是否按Skill定义的步骤执行。

下面以`CourseTestingSkill`为例进行评测：

#### 构建提示集：正向触发与负向控制

对单个Skill，**10-20个提示词就足以发现回归问题并验证改进**。关键是要覆盖不同的触发场景：

|id|shoule_trigger|prompt|
|-|-|-|
|test-01|true|“使用CourseTestingSkill对Python入门课程进行验收测试”|
|test-02|true|“帮我检查这门课程是否可以发布，需要验证代码示例和表单功能”|
|test-03|true|“对course_test_mock.html执行完整的发布前测试”|
|test-04|false|“帮我修复课程页面中的CSS样式问题”|

这四个测试用例分别测试不同的场景：

- **显式调用（test-01）**：直接命名Skill，验证`name`和`description`有没有被破坏。
- **隐式调用（test-02）**：描述场景但不提Skill名称。测试触发条件是否足够强。
- **上下文调用（test-03）**：添加具体文件名，测试在带噪声的提示中能否正确触发。
- **负向控制（test-04）**：不应触发`CourseTestingSkill`，用于捕获误触发。

把发现的新的失败案例添加到这个列表中。

#### 双层检查：客观+主观

Skill的SOP合规性需要同时检查“做了什么”和“做的好不好”，分别对应客观和主观两类检查器：

**客观检查-确定性检查器**：分析trace中的事件序列，验证关键步骤是否发生。

```py
def check_screenshot_taken(events):
    """检查是否执行了截图命令"""
    return any(
        e.get("type") == "tool_call" and
        "screenshot" in e.get("tool_name", "").lower()
        for e in events
    )

def check_report_generated(artifacts):
    """检查是否生成了测试报告文件"""
    return any(
        "test_report" in f.lower() or "测试报告" in f
        for f in artifacts
    )
```

这些检查器的价值在于**确定性且可调试**——检查失败时，可以打开执行记录，准确地看到每个工具调用地执行序列。

**主观检查-Rubric评分**：对于定性要求（报告结构、覆盖度、描述准确性），使用模型辅助评分并要求结构化响应：

```json
{
  “type”: “object”,
  “properties”: {
    “overall_pass”: { “type”: “boolean” },
    “score”: { “type”: “integer”, “minimum”: 0, “maximum”: 100 },
    “checks”: {
      “type”: “array”,
      “items”: {
        “type”: “object”,
        “properties”: {
          “id”: { “type”: “string” },
          “pass”: { “type”: “boolean” },
          “notes”: { “type”: “string” }
        },
        “required”: [“id”, “pass”, “notes”]
      }
    }
  },
  “required”: [“overall_pass”, “score”, “checks”]
}
```

把这个评分结果和下面的Rubric提示词一起发送给评分模型，让它返回结构化结果：

```
评估 CourseTestingSkill 生成的测试报告，检查以下要求：
- 是否包含所有必检项（标题、表单、边界条件）
- 每个检查项是否有明确的通过/失败状态
- 是否附带了截图证据
- 描述是否准确、无歧义

返回符合指定 Schema 的 JSON 结果，检查项 id 为：
completeness, status_clarity, evidence, accuracy
```

#### 迭代改进

**每次手动修复都是一个信号——把它转化为测试用例，确保Skill持续做对**。提示集合检查规则是或文档，随Skill的成熟而不断扩展。