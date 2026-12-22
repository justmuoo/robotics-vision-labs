"""
实验二 子步骤 4.1：直接调用 Ollama REST API 实现指令结构化解析

核心原理：
    不借助 LangChain 等封装框架，直接用 Python 的 requests 库向本地 Ollama 的
    HTTP 接口（http://localhost:11434/api/generate）发送 POST 请求，
    把“规则提示词 + 用户说的话”传给本地 qwen3.5:0.8b 模型，
    再把模型吐出的结果清洗校验成程序可直接使用的 JSON（如 {"grab": "boxred"}）。
"""

import requests

from instruction_utils import (
    DEFAULT_LLM_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_RESULT,
    SYSTEM_PROMPT,
    TEST_CASES,
    clean_and_validate_json,
)


def parse_instruction(
    instruction: str,
    model: str = DEFAULT_LLM_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    debug: bool = False,
) -> str:
    """
    直接调用本地 Ollama REST API，将自然语言指令解析为纯 JSON 字符串。

    参数：
        instruction: 用户输入的自然语言指令（例如 "请抓起红色积木"）
        model:       Ollama 本地模型名（默认 qwen3.5:0.8b）
        base_url:    Ollama 服务地址（默认 http://localhost:11434）
        debug:       是否打印模型刚吐出来的原始输出，方便调试排查
    返回：
        纯 JSON 字符串，例如 '{"grab": "boxred"}' 或 '{"grab": "none"}'
    """
    if not instruction or not instruction.strip():
        return DEFAULT_RESULT

    url = f"{base_url.rstrip('/')}/api/generate"

    # 组装发给 Ollama 的请求体：
    # - stream=False：关闭流式打字机效果，等模型整句生成完一次返回
    # - think=False：关闭 Qwen3.5 的长思考过程，避免把思考字数用完而没吐出 JSON
    # - temperature=0：让输出尽量稳定、不乱发挥
    # - num_predict=80：限制最多生成 80 个 token，防止啰嗦并加快响应
    payload = {
        "model": model,
        "prompt": f"{SYSTEM_PROMPT}\n\n用户指令：{instruction.strip()}",
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0,
            "num_predict": 80,
        },
    }

    try:
        # 向本地 Ollama 发送 HTTP POST 请求（最多等 15 秒）
        response = requests.post(url, json=payload, timeout=15)
        response.raise_for_status()

        # 取出模型原始回复文本，交由三层清洗与校验函数处理
        raw_response = response.json().get("response", "").strip()
        if debug:
            print(f"[调试-API] 模型原始输出: {repr(raw_response)}")

        return clean_and_validate_json(raw_response)

    except requests.exceptions.RequestException as exc:
        if debug:
            print(f"[调试-API] 请求 Ollama 失败: {exc}")
        return DEFAULT_RESULT
    except Exception as exc:
        if debug:
            print(f"[调试-API] 解析异常: {exc}")
        return DEFAULT_RESULT


def main() -> None:
    print("【子步骤 4.1：直接调用 Ollama REST API 指令解析测试】\n")
    for cmd in TEST_CASES:
        res = parse_instruction(cmd, debug=True)
        print(f"指令: {cmd}")
        print(f"解析结果: {res}\n")


if __name__ == "__main__":
    main()
