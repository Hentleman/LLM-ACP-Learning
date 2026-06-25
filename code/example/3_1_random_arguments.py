#example\3_1_random_arguments.py
from mylib.utils import print_stream_response
        
# deepseek-v4-flash模型：temperature的取值范围是[0, 2)，默认值为0.7(思考模式下无效)
# 设置temperature=0
print_stream_response(user_prompt="马也可以叫做", system_prompt="请帮我续写内容，字数要求是4个汉字以内。", temperature=0)
# 设置temperature=1.9
print_stream_response(user_prompt="马也可以叫做", system_prompt="请帮我续写内容，字数要求是4个汉字以内。", temperature=1.9)


# 设置top_p=0.001
print_stream_response(user_prompt="为一款智能游戏手机取名，可以是", system_prompt="请帮我取名，字数要求是4个汉字以内。", top_p=0.001)
# 设置top_p=0.8
print_stream_response(user_prompt="为一款智能游戏手机取名，可以是",system_prompt="请帮我取名，字数要求是4个汉字以内。", top_p=0.8)
