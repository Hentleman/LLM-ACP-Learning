# Agent基础

---

> Agent解决了大模型应用只能说不能做的问题。

## 1. 工具函数

之前编写的机器人只能从公司知识库中检索信息，或使用大模型的知识回答问题。如果想让机器人能够从互联网上搜集最新的资料，可以使用工具函数实现。

### 1.1 硬编码

硬编码是使用工具函数最简单的方式：在代码中编写一个函数用于联网搜索，用户提问后先调用这份函数进行搜索，然后把问题和搜索结果传给大模型生成回复。

```py
#example\8_1_hard_coding.py

# 1. 用户的原始请求
user_request = "你好，请帮我搜集一些关于 Transformer 模型的最新资料。"

# 2. “硬编码”执行工具函数
# 这里的 web_search 函数是模拟的，以聚焦于核心逻辑
def web_search(query: str):
    """模拟执行网络搜索并返回JSON格式的结果"""
    print(f"--- [工具执行中] 正在搜索: {query} ---")
    # 真实场景中，这里会调用一个真正的搜索引擎API
    return '''{
        "results": [
            {"title": "Attention Is All You Need (Transformer 论文原文)", "url": "https://arxiv.org/abs/1706.03762", "snippet": "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks... We propose a new simple network architecture, the Transformer, based solely on attention mechanisms..."},
            {"title": "The Illustrated Transformer – Jay Alammar", "url": "https://jalammar.github.io/illustrated-transformer/", "snippet": "A visual and intuitive explanation of the Transformer model."}
        ]
    }'''

tool_result = web_search(query=user_request)

print(f"用户请求: {user_request}")
print(f"工具结果: {tool_result}\n")


# 3. 将用户请求和工具结果拼接成一个提示，发送给大模型
#    目标是让模型基于结构化的工具输出，生成一句人类易于理解的回复。
completion = client.chat.completions.create(
    model="deepseek-v4-flash", 
    messages=[
        {'role': 'system', 'content': '你是一位课程研究助理，你的任务是根据工具的执行结果，向用户生成一句友好和清晰的回复。'},
        {'role': 'user', 'content': f'用户原始请求: "{user_request}"\n工具执行结果: {tool_result}'}
    ]
)

# 4. 输出模型的最终回复
final_response = completion.choices[0].message.content
print(f"模型生成的最终回复:\n{final_response}")
```

### 1.2 局限性

硬编码的方式简单有效，但有局限性：仅适用有且仅有一个工具、且每次都要调用的场景。如果需要更多工具，无法灵活切换。

## 2. 意图识别

可以让Agent自己决定用什么工具。

### 2.1 简单的关键词匹配

编写一个路由器， 通过 `if/elseif` 和关键字来判断用户意图。

```py
#example\8_2_intent_recongnition.py

from mylib.test_web_search import web_search, search_arxiv_paper, fetch_webpage_content

# 使用路由器进行意图识别
user_request = "你好，请帮我搜集一些关于 Transformer 模型的最新资料。"

def route_to_tool(user_input):
    if "论文" in user_input or "arxiv" in user_input:
        return "search_arxiv_paper"
    elif "搜索" in user_input or "查找" in user_input or "资料" in user_input:
        return "web_search"
    elif "总结" in user_input or "内容" in user_input or "http" in user_input:
        return "fetch_webpage_content"
    # ... 你需要在这里不断添加 elif 判断
    else:
        return "no_tool_needed"

tool_result = web_search(query=user_request)

print(f"用户请求: {user_request}")
print(f"工具结果: {tool_result}\n")

completion = client.chat.completions.create(
    model="deepseek-v4-flash", 
    messages=[
        {'role': 'system', 'content': '你是一位课程研究助理，你的任务是根据工具的执行结果，向用户生成一句友好和清晰的回复。'},
        {'role': 'user', 'content': f'用户原始请求: "{user_request}"\n工具执行结果: {tool_result}'}
    ]
)

final_response = completion.choices[0].message.content
print(f"模型生成的最终回复:\n{final_response}")
```

> 这种方式**脆弱且难以维护**，一旦用户的问题中不包含关键词，路由器就无法识别出用户的意图。

### 2.2 基于大模型的意图识别

可以把意图识别交给大模型来做：在提示词中列出所有工具，让大模型决定调用哪一个工具。

```py
#example\8_2_intent_recongnition.py

# 基于大模型的意图识别
def get_tool_decision_from_llm(user_request):
    from textwrap import dedent
    
    # 使用 dedent 移除为了代码美观而添加的缩进，
    # 避免这些格式化用的tab/空格被传递给大模型
    prompt = dedent(f"""
        你是一个智能助理的路由模块。你的任务是根据用户的请求，从下面的工具列表中选择最合适的工具来解决问题，并给出入参。

        [可用工具列表]
        1. web_search: 用于在互联网上搜索通用信息。
        2. search_arxiv_paper: 用于在 Arxiv.org 上搜索学术论文。
        3. fetch_webpage_content: 用于获取指定URL的网页内容。

        [用户请求]
        "{user_request}"

        [决策]
        请告诉用户你的决定。
    """)
    completion = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[
            {'role': 'user', 'content': prompt}
        ],
        temperature=0.0 # 使用低 temperature 以获得更确定的决策
    )
    decision = completion.choices[0].message.content
    return decision

# --- 测试用例 ---
request = "帮我找一下那篇经典的 Transformer 论文，标题是 'Attention Is All You Need'"
decision = get_tool_decision_from_llm(request)
print(f"用户请求: \"{request}\"")
print(f"模型决策: {decision}\n")
```

## 3. 确保可靠

### 3.1 结构化输出

**结构化输出**可以确保工具调用的结果可靠。

在使用大模型进行工具调用后，需要解析和执行大模型的决策结果。但大模型返回的结果夹杂自然语言，且没有固定的格式。而我们需要的是易于解析的、确定的数据格式。因此要让模型按照预设的、严格的结构化格式进行输出。

例如常用的 JSON 格式：

```json
{
  "tool_name": "search_arxiv_paper",
  "parameters": {
    "query": "Attention Is All You Need"
  }
}
```

### 3.2 构建“引导-校验-重试”闭环

为了确保模型能稳定、严格的按照定义好的 JSON 格式进行输出，需要建立一套清晰的流程。

1. **定义结构**：需要精确的定义期望的输出结构。可以使用 JSON Schema、Pydantic 等方式定义数据模型。对结构的定义明确了最终输出的 JSON 的字段及其类型，是整个流程的基石。
2. **构建提示词**：提示词中不仅要包含任务指令，还应包含完整的定义，并提供输出示例。这样可以让模型更好的理解你的要求。
3. **校验与重试**：收到大模型输出后，必须对输出结构进行校验，如果校验失败，应该捕捉错误信息，并将错误回答及错误信息发给模型，让它重新生成。

```py
#example\8_3_structured_output.py

import json
from textwrap import dedent
from typing import Union, Literal
from pydantic import BaseModel, Field, ValidationError, TypeAdapter

# 1. 为与课程研究相关的工具定义 Pydantic 参数模型
class WebSearchParams(BaseModel):
    query: str = Field(description="用于网络搜索的关键词。")

class SearchArxivParams(BaseModel):
    query: str = Field(description="用于在 Arxiv.org 上搜索的论文标题或关键词。")

# 2. 定义工具调用模型，将工具名与对应的参数模型绑定
class WebSearchCall(BaseModel):
    tool_name: Literal["web_search"]
    parameters: WebSearchParams

class SearchArxivCall(BaseModel):
    tool_name: Literal["search_arxiv_paper"]
    parameters: SearchArxivParams

# 使用 Union 类型，表示模型最终的决策是这两种调用中的一种
ToolCall = Union[WebSearchCall, SearchArxivCall]

# 3. 构建提示词，包含清晰的指令、工具定义和示例
def build_prompt(user_request: str) -> str:
    return dedent(f"""
        你的任务是根据用户的请求，从可用工具列表中选择最合适的工具，并以严格的 JSON 格式输出调用信息。

        # 可用工具:
        - `web_search(query: str)`: 当需要搜索通用信息、新闻或非学术性内容时使用。
        - `search_arxiv_paper(query: str)`: 当需要搜索学术论文，特别是来自 Arxiv.org 的论文时使用。

        # 输出格式要求:
        你必须严格按照以下 JSON 结构输出，不要包含任何额外的自然语言解释。

        {{
        "tool_name": "工具名称",
        "parameters": {{
            "参数名": "参数值"
        }}
        }}

        # 示例:
        用户请求: "最近AI领域有什么好玩的新闻？"
        你的输出:

        {{
        "tool_name": "web_search",
        "parameters": {{
            "query": "AI领域最新新闻"
        }}
        }}


        # 用户请求:
        "{user_request}"

        # 你的输出:
    """)

# 4. 调用并验证（带重试）
def get_structured_output(user_request: str, max_retries: int = 2):
    messages = [{'role': 'user', 'content': build_prompt(user_request)}]
    adapter = TypeAdapter(ToolCall)
    
    for attempt in range(max_retries):
        # 此处为对大模型服务的API调用，为保证课程的通用性，具体实现已省略
        # 你可以替换成自己的代码，例如 client.chat.completions.create(...)
        response = client.chat.completions.create(
            model="deepseek-v4-flash", 
            messages=messages, 
            temperature=0
        )
        raw_output = response.choices[0].message.content
        
        try:
            # 解析并验证
            data = json.loads(raw_output.strip('```json').strip('```'))
            # 使用Pydantic模型验证解析后的数据
            validated_data = adapter.validate_python(data)
            return validated_data.model_dump()
        except (json.JSONDecodeError, ValidationError) as e:
            # 如果失败，则将错误信息和原始输出都加入到对话历史中，以便模型进行修正
            messages.extend([
                {'role': 'assistant', 'content': raw_output},
                {'role': 'user', 'content': f"格式错误: {e}，请严格按照JSON格式重新输出"}
            ])
    
    return None

# 使用
# 假设 client 变量已在别处初始化
user_request = "帮我找一下那篇经典的 Transformer 论文，标题是 'Attention Is All You Need'"
result = get_structured_output(user_request)

if result:
    print(json.dumps(result, indent=2, ensure_ascii=False))
```

## 4. 函数调用（Function Calling）

函数调用是目前的主流方案。为了简化开发流程，很多大模型服务商已经在API中内置了**函数调用（Function Calling）/ 工具调用（Tool Calling）**。

### 4.1 工作原理

以 OpenAI SDK为例：
- **工具定义（Tool Definition）**：在`tools`参数中定义可用的工具，并描述每个工具的 `name` 、`description` 和 `parameters`。
- **调用决策（Call Decision）**：模型根据用户输入和工具定义，自动决策是否需要调用工具。调用后会在响应中返回 `tool_calls`，包含要调用的函数名和参数 JSON。
- **执行与返回（Execute & Return）**：需要做：
    1. 解析 `tool_calls` 中的函数名和参数。
    2. 在代码中执行对应的函数。
    3. 将函数执行结果包装成 `role:"tool"` 的 message。
    4. 再次调用 API，将工具执行结果发送给模型。
    5. 模型基于工具返回的结果，生成最终的回复。

![函数调用](./resources/8_1.png)


```py
#example\8_4_function_calling.py

import json
# 1. 定义工具列表，包含每个函数的JSON Schema描述
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_arxiv_paper",
            "description": "在 Arxiv.org 上搜索学术论文",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "论文的标题或关键词"},
                },
                "required": ["query"],
            },
        }
    }
]

# 2. 发起第一次API调用，让模型决策
messages = [{"role": "user", "content": "帮我找一下那篇经典的 Transformer 论文 'Attention Is All You Need'"}]
response = client.chat.completions.create(
    model="deepseek-v4-flash", 
    messages=messages, 
    tools=tools, 
    tool_choice="auto"
)
response_message = response.choices[0].message

# 3. 检查模型是否决定调用工具并执行
if response_message.tool_calls:
    tool_call = response_message.tool_calls[0]
    function_name = tool_call.function.name
    function_args = json.loads(tool_call.function.arguments)
    print(f"模型决定调用工具: `{function_name}`")
    print(f"参数: {function_args}")
    
    # 这里我们模拟函数执行结果
    tool_result = json.dumps({"paper_id": "1706.03762", "url": "https://arxiv.org/abs/1706.03762", "title": "Attention Is All You Need"})
    print(f"工具执行结果: {tool_result}")
    # 4. 将模型的决策和工具的执行结果一起传回，让模型生成最终答复
    messages.append(response_message)
    messages.append(
        {"tool_call_id": tool_call.id, "role": "tool", "name": function_name, "content": tool_result}
    )
    
    final_response = client.chat.completions.create(
        model="deepseek-v4-flash", 
        messages=messages
    )
    print("\n模型的最终回复:")
    print(final_response.choices[0].message.content)
```

### 4.3 ReAct 模式

**ReAct 模式**是一种**思考-行动-观察**循环模式，按此模式工作的 Agent 被称为 **ReAct Agent**。

在刚刚的示例代码中，**工具调用的结果需要通过第二次API调用传递给大模型**。ReAct 模式下，大模型会**观察**工具调用的结果，**思考**任务是否完成，然后决定给出最终答案还是继续**行动**。

手动实现 ReAct Agent的循环逻辑较为复杂（需要处理状态管理、多轮调用、错误重试等）。

可以使用生产级框架 [AgentScope]() 来简化开发流程，它封装了 ReAct Agent 和工具调用的完整逻辑。

> **AgentScope核心优势：**
> - **开箱即用的 ReAct Agent**：内置完整的“思考-行动-观察”的循环逻辑。
> - **灵活的工具管理**：通过 `Toolkit` 类统一管理工具函数，自动解析 JSON。
> - **多模态支持**：兼容多种主流 LLM API。
> - **状态管理**：自动处理对话历史、工具调用记录等状态。
> - **异步支持**：核心功能支持异步调用，提升性能。

![AgentScope](./resources/8_2.png)

```py
#example\8_5_AgentScope.py

import asyncio
from agentscope.agent import ReActAgent
from agentscope.tool import Toolkit, ToolResponse
from agentscope.model import OpenAIChatModel
from agentscope.message import Msg, TextBlock
from agentscope.formatter import DeepSeekChatFormatter

# 1. 定义一个工具，使用 ToolResponse 返回结果
def search_arxiv_paper(query: str) -> ToolResponse:
    """在 Arxiv.org 上搜索学术论文。
    
    Args:
        query (str): 搜索关键词
    """
    print(f"--- [工具执行中] 正在 Arxiv 搜索: {query} ---")
    # 此处模拟搜索结果
    paper_url = "https://arxiv.org/abs/1706.03762"
    return ToolResponse(
        content=[
            TextBlock(
                type="text",
                text=f"已成功找到论文 '{query}'，你可以在这里访问：{paper_url}",
            )
        ]
    )
async def run_agentscope_example():
    # 2. 将工具函数注册到工具箱(Toolkit)中
    toolkit = Toolkit()
    toolkit.register_tool_function(search_arxiv_paper)
    
    # 3. 创建一个 ReActAgent 并为其配备工具箱
    agent = ReActAgent(
        name="Course Research Agent",
        sys_prompt="你是一个课程研究助理，擅长帮人搜集和整理学习资料。",
        model=OpenAIChatModel(
            model_name="deepseek-v4-flash",
            api_key=os.environ.get("API_KEY"),
            client_kwargs={"base_url": "https://api.deepseek.com"}
        ),
        toolkit=toolkit,
        formatter=DeepSeekChatFormatter()
    )
    
    # 4. 向 Agent 发送消息，它会自动完成所有步骤
    user_request = "帮我找一下那篇经典的 Transformer 论文 'Attention Is All You Need'"
    msg = Msg(name="user", content=user_request, role="user")
    
    print(f"用户请求: {user_request}\n")
    await agent(msg)

asyncio.run(run_agentscope_example())
```

与手动实现函数调用相比，AgentScope 的优势在于：

1. **工具调用更简洁**：只需要写普通 Python 函数，框架会自动解析生成 JSON。
2. **无需手动解析**：`ReActAgent` 内部自动处理 `tool_calls` 的解析、函数执行、结果包装等步骤。
3. **自动管理对话历史**：框架会自动记录用户消息、工具调用、工具结果等，无需手动维护。
4. **支持多轮工具调用**：如果一次工具调用无法解决问题，Agent 会自动继续思考并调用更多工具，直到完成任务。


## 5. MCP 协议

### 5.1 介绍

MCP（Model Context Protocol，模型上下文协议）是一个开放标准，旨在为 AI 应用（特别是大语言模型）与外部数据源、工具之间建立统一的连接方式。

MCP 协议被业界视为 AI 领域的“USB-C 接口”或“万能插座”，目标是让 AI 应用连接外部世界像“搭积木”一样简单

使用 MCP 协议可以实现工具的规模化管理。

在 MCP 出现之前，开发者调用一个工具需要了解它的 Schema 并进行硬编码，这导致开发工作繁琐、代码复用性差，且项目难以扩展，维护成本高；且模型无法主动发现工具，必须由开发者教给模型。

### 5.2 MCP 的解耦思想

MCP的核心思想是：谁提供工具，谁定义工具。

MCP中，工具提供方被称为 MCP Server，负责声明工具（名称、描述和参数）；工具消费方被称为 MCP Client，负责连接 MCP Server 并拉取工具定义。这样 Agent 只需要集成 MCP Client，就能动态发现并拉取 MCP Server 声明的最新能力定义，无需在代码中硬编码工具 Schema。

![MCP](./resources/8_3.png)

### 5.3 用 MCP 重构 web_search 工具调用

#### 5.3.1 本地调试 MCP Client

先实现本地的 MCP Server 和 MCP Client：

MCP 官方 Python SDK 提供了 `FastMCP` 框架，可以快速把 `web_search` 函数改造为 MCPServer：
```py
# tools\run_mcp_server_example.py

from datetime import datetime
from mcp.server.fastmcp import FastMCP

# 创建本地 MCP Server 实例，模拟联网搜索服务
mcp = FastMCP("MockWebSearch")

# @mcp.tool() 装饰器把普通函数注册为 MCP 工具
@mcp.tool()
def web_search(query: str, max_results: int = 3) -> str:
    """模拟联网搜索，根据关键词返回搜索结果。

    Args:
        query: 搜索关键词
        max_results: 最大返回结果数量，默认为 3
    """
    mock_db = {
        "大型语言模型": [
            {"title": "GPT-5 发布：多模态能力再次突破",
             "snippet": "OpenAI 发布了 GPT-5，在推理和多模态理解方面取得显著进步。",
             "date": "2026-04-10"},
            {"title": "Qwen3 开源模型系列全面升级",
             "snippet": "阿里云通义千问发布 Qwen3，在数学推理、代码生成等方面全面超越前代。",
             "date": "2026-04-08"},
            {"title": "大语言模型在科学发现中的应用综述",
             "snippet": "Nature 综述总结了 LLM 在药物发现、材料科学等领域的最新应用。",
             "date": "2026-04-05"},
        ],
    }

    results = []
    for key, items in mock_db.items():
        if key in query or query in key:
            results.extend(items)
    if not results:
        results = [{"title": f"关于「{query}」的搜索结果",
                    "snippet": f"这是关于「{query}」的模拟结果。",
                    "date": datetime.now().strftime("%Y-%m-%d")}]

    lines = [f"搜索「{query}」共找到 {len(results[:max_results])} 条结果：\n"]
    for i, r in enumerate(results[:max_results], 1):
        lines.append(f"{i}. 【{r['title']}】\n   {r['snippet']}\n   日期: {r['date']}\n")
    return "\n".join(lines)

if __name__ == "__main__":
    # 以 stdio 方式启动，等待 Client 端（父进程）通过 stdin/stdout 通信
    mcp.run(transport="stdio")
```

使用MCP Client 调用工具：
```py
#example\8_6_MCP_Client.py

import asyncio
import os
import sys
from agentscope.agent import ReActAgent
from agentscope.mcp import StdIOStatefulClient
from agentscope.tool import Toolkit
from agentscope.model import OpenAIChatModel
from agentscope.message import Msg
from agentscope.formatter import DeepSeekChatFormatter

async def run_local_mcp_example():
    # 1. 配置 MCP 客户端，指向本地工具服务
    #    这里通过 stdio 启动 run_mcp_server_example.py（模拟联网搜索MCP服务）
    web_search_client = StdIOStatefulClient(
        name="web_search_service", # 当前客户端的名称
        command=sys.executable, # 使用子进程启动 MCP Server
        args=["../tools/run_mcp_server_example.py"], # 本地 MCP Server 脚本
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    await web_search_client.connect() # stdio 有状态客户端需要显式连接
    
    # 2. 工具发现：Client 自动向 Server 询问"你有什么工具？"
    #    Server 返回工具清单，注册到 Agent 的工具箱中
    toolkit = Toolkit()
    await toolkit.register_mcp_client(web_search_client)
    
    # 3. 创建 ReAct Agent，配备工具箱
    agent = ReActAgent(
        name="Research Assistant Agent",
        sys_prompt="你是一个课程研究助理，擅长使用工具搜集和整理最新的教学素材。",
        model=OpenAIChatModel(
            model_name="deepseek-v4-flash",
            api_key=os.environ.get("API_KEY"),
            client_kwargs={"base_url": "https://api.deepseek.com"}
        ),
        toolkit=toolkit,
        formatter=DeepSeekChatFormatter()
    )
    
    # 4. 发起任务
    user_request = "我正在为'大模型原理'课程搜集素材，请帮我搜索一下最近关于'大型语言模型'的最新进展。"
    msg = Msg(name="user", content=user_request, role="user")
    
    print(f"用户请求: {user_request}\n")
    response_msg = await agent(msg)
    
    await web_search_client.close() # stdio 有状态客户端用完后需要显式关闭

asyncio.run(run_local_mcp_example())
```

Agent 启动时，MCP Client **自动连接 MCP Server，拉取工具清单（名称、描述、参数）**。之后与 Function Calling 相似：选择工具、生成参数、执行调用、返回结果。

![MCP 流程](./resources/8_4.png)


#### 5.3.2 接入线上 MCP 服务

仅需要修改 Client 的传输方式（以[阿里云百炼的联网搜索](https://bailian.console.aliyun.com/cn-beijing?tab=mcp#/mcp-market/detail/WebSearch)为例）：

```py
web_search_client = HttpStatelessClient(
    name="web_search_service", # 为这个客户端起一个名字
    transport="streamable_http",
    url="https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp",
    headers={"Authorization": "Bearer " + os.environ.get("API_KEY")},
)
```