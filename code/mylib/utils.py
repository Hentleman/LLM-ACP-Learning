from openai import OpenAI
import os

#加载APIKey
from mylib.load_config import load_key
load_key()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url="https://api.deepseek.com" #DeepSeek的api地址，其他模型需要自己查阅文档
)

def get_stream_response(user_prompt, system_prompt, temperature, top_p):
    response = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        extra_body={"thinking": {"type": "disabled"}},  #deepseek思考模式不支持temperature、top_p、presence_penalty、frequency_penalty 参数
        temperature=temperature,
        top_p=top_p,
        stream=True
    )
    
    for chunk in response:
        yield chunk.choices[0].delta.content

# temperature，top_p的默认值使用deepseek-v4-flash模型的默认值
def print_stream_response(user_prompt, system_prompt, temperature=0.7, top_p=0.8, iterations=10):
    for i in range(iterations):
        print(f"输出 {i + 1} : ", end="")
        response = get_stream_response(user_prompt, system_prompt, temperature, top_p)
        output_content = ''
        for chunk in response:
            if chunk:
                output_content += chunk
        print(output_content)