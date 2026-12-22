"""
实验二 步骤5：语音识别与本地大模型端到端指令解析系统。
"""

import argparse

from instruction_utils import (
    DEFAULT_LLM_MODEL,
    DEFAULT_OLLAMA_URL,
    check_ollama_service,
)
from step3_speech_to_text import DEFAULT_MODEL as DEFAULT_WHISPER_MODEL
from step3_speech_to_text import RealTimeSpeechRecognizer
from step4_1_ollama_api import parse_instruction as parse_via_api
from step4_2_langchain import parse_instruction_langchain as parse_via_langchain


class VoiceCommandPipeline(RealTimeSpeechRecognizer):
    """端到端语音指令处理系统：语音识别 (Whisper) -> 结构化指令解析 (Ollama Qwen)。"""

    def __init__(
        self,
        whisper_model: str = DEFAULT_WHISPER_MODEL,
        llm_model: str = DEFAULT_LLM_MODEL,
        backend: str = "api",
        ollama_url: str = DEFAULT_OLLAMA_URL,
    ):
        # 端到端系统直接输出结构化 JSON，不再需要额外操作剪贴板
        super().__init__(model_size=whisper_model, copy_to_clipboard=False)
        self.llm_model = llm_model
        self.backend = backend
        self.ollama_url = ollama_url

    def get_banner_title(self) -> str:
        return "语音指令端到端处理系统"

    def on_after_model_load(self) -> None:
        """在 Whisper 和麦克风准备好之后，检查本地 Ollama 指令解析器是否就绪。"""
        ok, msg = check_ollama_service(base_url=self.ollama_url, model=self.llm_model)
        if ok:
            print(f"指令解析器初始化完成！（方式: {self.backend} | {msg}）")
        else:
            print(f"⚠️ 指令解析器警告: {msg}")
            print("   程序仍会继续启动，但语音识别后的解析结果将默认返回 {\"grab\": \"none\"}。")

    def on_recognized_text(self, text: str) -> None:
        """
        拿到 Whisper 识别出来的文字后，立刻送给本地 Ollama 大模型解析成 JSON。
        """
        print(f"识别结果: {text}")
        print("正在解析指令...")

        if self.backend == "langchain":
            structured_json = parse_via_langchain(
                text,
                model=self.llm_model,
                base_url=self.ollama_url,
            )
        else:
            structured_json = parse_via_api(
                text,
                model=self.llm_model,
                base_url=self.ollama_url,
            )

        print(f"结构化结果: {structured_json}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="步骤5：语音识别 + 本地大模型端到端处理系统")
    parser.add_argument(
        "--whisper-model",
        default=DEFAULT_WHISPER_MODEL,
        help=f"Whisper 模型大小（默认 {DEFAULT_WHISPER_MODEL}）",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_LLM_MODEL,
        help=f"Ollama 大模型名称（默认 {DEFAULT_LLM_MODEL}）",
    )
    parser.add_argument(
        "--backend",
        choices=("api", "langchain"),
        default="api",
        help="指令解析后端：api（直接调用 REST API）或 langchain（默认 api）",
    )
    args = parser.parse_args()

    pipeline = VoiceCommandPipeline(
        whisper_model=args.whisper_model,
        llm_model=args.llm_model,
        backend=args.backend,
    )
    pipeline.run()


if __name__ == "__main__":
    main()
