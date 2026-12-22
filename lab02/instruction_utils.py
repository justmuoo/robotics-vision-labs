"""
实验二共用工具模块：提示词规则、Ollama 服务检查与 JSON 清洗校验。
"""

import json
import re
import requests

# 默认本地 Ollama 服务地址和模型名称
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_LLM_MODEL = "qwen3.5:0.8b"

# 允许输出的合法抓取值集合（除此之外一律视为无效）
ALLOWED_GRAB_VALUES = {"boxred", "boxgreen", "boxblue", "boxyellow", "none"}

# 任何异常或无法解析时的安全兜底返回值
DEFAULT_RESULT = json.dumps({"grab": "none"}, ensure_ascii=False)

# 提示词工程（Prompt Engineering）：用明确的规则 + 少样本示例约束本地小模型只吐出纯 JSON
SYSTEM_PROMPT = """把用户的抓取请求转成只含 grab 的 JSON 对象。
允许的目标为红色 boxred、黄色 boxyellow、绿色 boxgreen、蓝色 boxblue。
仅接受明确要抓一种颜色的命令。取消、停止、拒绝、颜色冲突或信息不足时选 none。
例如“把蓝块拿过来”输出 {"grab":"boxblue"}，而“蓝色的别动”输出 {"grab":"none"}。
只返回对象，不要解释。"""

TEST_CASES = [
    "取一块红色方块", "夹住绿色的", "我要黄色方块", "把蓝块拿过来",
    "停止", "蓝色的别动", "不抓黄色的了", "红色和绿色都拿", "取一块",
]


def check_ollama_service(
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_LLM_MODEL,
) -> tuple[bool, str]:
    """
    检查本地 Ollama 服务是否启动，以及目标模型是否已拉取就绪。
    返回: (是否可用, 提示信息)
    """
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        if model in models:
            return True, f"Ollama 服务正常，已检测到模型 [{model}]"
        return True, f"Ollama 服务正常，但本地模型列表 {models} 中未精确匹配 [{model}]"
    except requests.exceptions.ConnectionError:
        return False, f"无法连接到本地 Ollama ({base_url})，请先启动 Ollama（或运行 ollama serve）"
    except Exception as exc:
        return False, f"检查 Ollama 服务失败: {exc}"


def clean_and_validate_json(raw_response: str) -> str:
    """提取单个抓取对象，拒绝歧义或未知类别。"""
    if not isinstance(raw_response, str):
        return DEFAULT_RESULT
    found = re.findall(r"\{[^{}]*\}", raw_response)
    if len(found) != 1 or raw_response.count("{") != 1 or raw_response.count("}") != 1:
        return DEFAULT_RESULT
    try:
        pairs = json.loads(found[0].replace("'", '"'), object_pairs_hook=list)
    except ValueError:
        return DEFAULT_RESULT
    if len(pairs) != 1 or pairs[0][0] != "grab":
        return DEFAULT_RESULT
    key = str(pairs[0][1]).lower().strip()
    return json.dumps(dict(grab=key)) if key in ALLOWED_GRAB_VALUES else DEFAULT_RESULT
