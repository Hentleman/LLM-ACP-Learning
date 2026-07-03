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