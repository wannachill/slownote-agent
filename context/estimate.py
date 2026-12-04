"""上下文 token 估算：CJK 感知的保守上界，不是真实分词器。

预算分配必须先知道每段占多少。项目不引入 tokenizer 依赖（tiktoken 未安装，
DeepSeek 分词器需要联网取权重），所以这里给的是上界估算：

- CJK 字符（汉字、假名、全角标点）按 1 token/字。主流分词器对中文的实际比值
  多在 0.6–1.5 字/token，取 1.0 是刻意偏保守：宁可少放内容，也不让请求超限。
- 其余字符（拉丁字母、数字、ASCII 标点、空白）按 4 字符/token，向上取整。

它回答「会不会超预算」，不回答「账单多少钱」。将来接真实分词器时只替换本模块
实现，budget 与 pipeline 的调用方不用改。
"""

import json
import math
from typing import Any, Mapping, Sequence

# 校准参数：只有在拿到真实 usage 数据后才应调整，不要在调用处临时改。
CJK_TOKENS_PER_CHAR = 1
ASCII_CHARS_PER_TOKEN = 4
# 每条消息的 role 标记与分隔符开销，取经验值；影响量级远小于正文。
MESSAGE_OVERHEAD = 4

_CJK_RANGES = (
    (0x3000, 0x303F),   # CJK 标点：、。「」
    (0x3040, 0x30FF),   # 平假名与片假名
    (0x3400, 0x4DBF),   # 扩展 A
    (0x4E00, 0x9FFF),   # 基本汉字
    (0xAC00, 0xD7AF),   # 韩文音节
    (0xF900, 0xFAFF),   # 兼容汉字
    (0xFF00, 0xFFEF),   # 全角形式
)


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return any(start <= code <= end for start, end in _CJK_RANGES)


def estimate_text(text: str) -> int:
    """单段文本的 token 上界估算；空文本为 0。"""
    if not text:
        return 0
    cjk = sum(1 for char in text if _is_cjk(char))
    return cjk * CJK_TOKENS_PER_CHAR + math.ceil((len(text) - cjk) / ASCII_CHARS_PER_TOKEN)


def estimate_tool_schemas(tools: Sequence[Mapping[str, Any]]) -> int:
    """按实际传给模型的工具列表估算；无工具时客户端省略该字段。"""
    return estimate_text(json.dumps(list(tools), ensure_ascii=False)) if tools else 0


def estimate_messages(messages: Sequence[Mapping[str, Any]]) -> int:
    """整轮请求的估算，含 assistant 消息里的 tool_calls 参数。

    工具参数字符串往往是隐藏的大头：一次 query_records 的 arguments 可能比
    用户这句话长得多，漏算会让预算形同虚设。
    """
    total = 0
    for message in messages:
        total += MESSAGE_OVERHEAD
        total += estimate_text(str(message.get("content") or ""))
        for call in message.get("tool_calls") or ():
            function = call.get("function") or {}
            total += MESSAGE_OVERHEAD
            total += estimate_text(str(function.get("name") or ""))
            total += estimate_text(str(function.get("arguments") or ""))
    return total
