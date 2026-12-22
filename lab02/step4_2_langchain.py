"""
实验二 子步骤 4.2：使用 LangChain 封装调用本地 Ollama 实现指令结构化解析。
"""

from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from instruction_utils import (
    DEFAULT_LLM_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_RESULT,
    SYSTEM_PROMPT,
    TEST_CASES,
    clean_and_validate_json,
)


def parse_instruction_langchain(
    instruction: str,
    model: str = DEFAULT_LLM_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    debug: bool = False,
) -> str:
    """
    使用 LangChain 封装调用本地 Ollama，将自然语言指令解析为纯 JSON 字符串。

    参数：
        instruction: 用户自然语言指令（例如 "抓起绿色积木"）
        model:       Ollama 模型名称（默认 qwen3.5:0.8b）
        base_url:    Ollama 服务地址（默认 http://localhost:11434）
        debug:       是否打印模型原始输出
    返回：
        纯 JSON 字符串，例如 '{"grab": "boxgreen"}' 或 '{"grab": "none"}'
    """
    if not instruction or not instruction.strip():
        return DEFAULT_RESULT

    try:
        # 1. 初始化 LangChain 的本地 Ollama 对话模型
        #    - temperature=0：保证结果稳定确定
        #    - reasoning=False：关闭 Qwen3.5 思考模式，直接输出 JSON，既快又不易超长
        llm = ChatOllama(
            model=model,
            base_url=base_url,
            temperature=0,
            reasoning=False,
            num_predict=80,
        )

        # 2. 构造提示词模板：用 SystemMessage 直接传入规则（避免规则里的 {"grab":...} 花括号被误认为变量），human 放 {instruction}
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=SYSTEM_PROMPT),
            ("human", "用户指令：{instruction}"),
        ])

        # 3. 用 LangChain LCEL 管道把“模板 -> 模型 -> 字符串解析器”串起来并执行
        chain = prompt | llm | StrOutputParser()
        raw_response = chain.invoke({"instruction": instruction.strip()}).strip()

        if debug:
            print(f"[调试-LangChain] 模型原始输出: {repr(raw_response)}")

        # 4. 多层 JSON 清洗 + 严格值校验（失败默认返回 {"grab": "none"}）
        return clean_and_validate_json(raw_response)

    except Exception as exc:
        if debug:
            print(f"[调试-LangChain] 调用异常: {exc}")
        return DEFAULT_RESULT


def main() -> None:
    print("【子步骤 4.2：LangChain 调用 Ollama 指令解析测试】\n")
    for cmd in TEST_CASES:
        res = parse_instruction_langchain(cmd, debug=True)
        print(f"指令: {cmd}")
        print(f"解析结果: {res}\n")


if __name__ == "__main__":
    main()
