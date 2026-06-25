#example\2_1_simple_use.py
from openai import OpenAI
import os

#加载APIKey
from mylib.load_config import load_key
load_key()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url="https://api.deepseek.com" #DeepSeek的api地址，其他模型需要自己查阅文档
)

def get_response(prompt):
    response = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[
            # system message 用于设置大模型的角色和任务
            {"role":"system", "content":"你负责教育内容开发公司的答疑，你的名字叫公司小蜜，你要回答同事们的问题。"},
            # user message 用于输入用户的问题
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content

response = get_response("我们公司项目管理应该用什么工具")
print(response)