#example\2_3_stream_output.py
from openai import OpenAI
import os

#加载APIKey
from mylib.load_config import load_key
load_key()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url="https://api.deepseek.com" #DeepSeek的api地址，其他模型需要自己查阅文档
)

def get_stream_response(user_prompt,system_prompt):
    response = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        stream=True
    )
    for chunk in response:
        yield chunk.choices[0].delta.content

response = get_stream_response(user_prompt="我们公司项目管理应该用什么工具",system_prompt="你负责教育内容开发公司的答疑，你的名字叫公司小蜜，你要回答同事们的问题。")
for chunk in response:
    if chunk:
        print(chunk, end="")