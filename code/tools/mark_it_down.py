#tools\mark_it_down.py

import os
import sys

# 获取当前脚本所在的绝对目录
script_dir = os.path.dirname(os.path.abspath(__file__))
# 切换到脚本所在目录的父级下的 course_core (这里需根据实际结构调整)
target_dir = os.path.dirname(script_dir)
os.chdir(target_dir)
sys.path.insert(0, os.getcwd())

from markitdown import MarkItDown
# 创建转换器实例
md = MarkItDown()

# 转换文件
result = md.convert("docs/内容公司各部门职责与关键角色联系信息汇总.pdf")

# 获取转换后的Markdown内容
with open('docs/markdown/test.md', "w", encoding='utf-8') as f:
    f.write(result.text_content)


import pymupdf4llm
# 转换PDF为Markdown
md_text = pymupdf4llm.to_markdown("docs/内容公司各部门职责与关键角色联系信息汇总.pdf")

# 打印或保存结果
print(md_text)

# 保存为文件
with open('docs/markdown/test.md', "w", encoding="utf-8") as f:
    f.write(md_text)