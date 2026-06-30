#example\8_6_MCP_Client.py

import os
from openai import OpenAI

from mylib.load_config import load_key
load_key()

client = OpenAI(
    api_key=os.getenv("API_KEY"), 
    base_url="https://api.deepseek.com"
)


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