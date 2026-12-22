"""模块 1：语音与文字指令解析（支持按住空格说话、自动增益、繁简/否定校验与本地 Ollama 解析）。"""

from __future__ import annotations

import ctypes
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ==================== 1. 类别映射表与数据结构 ====================

# 实验二大模型输出的关键词 -> 实验十一 YOLO 类别名；"exit" 表示语音退出口令
GRAB_TO_YOLO_CLASS: dict[str, str | None] = {
    "boxred": "red_cube",
    "boxgreen": "green_cube",
    "boxblue": "blue_cube",
    "boxyellow": "yellow_cube",
    "none": None,
}

CN_CHAR_TO_CLASS: dict[str, str] = {
    "红": "red_cube",
    "绿": "green_cube",
    "蓝": "blue_cube",
    "黄": "yellow_cube",
}

CLASS_CN_NAME: dict[str, str] = {
    "red_cube": "红色方块",
    "green_cube": "绿色方块",
    "blue_cube": "蓝色方块",
    "yellow_cube": "黄色方块",
}

EXIT_COMMANDS = {"结束循环", "退出循环", "停止循环", "结束抓取", "退出"}
NEGATIVE_WORDS = ("不", "别", "无", "没", "勿", "停止", "取消", "不要", "禁止", "放弃", "算了")


@dataclass
class VoiceParseResult:
    """指令解析模块的统一输出结构（交给 main.py 传递给下一步视觉模块，并记录耗时）。"""

    raw_text: str             # 用户原话（语音转写文本或键盘输入文本）
    grab_key: str             # 大模型返回的 grab 值（"boxred" / "none" / "exit"）
    target_class: str | None  # 映射后的 YOLO 目标类别名（不抓取时为 None）
    voice_ms: float           # 语音转文字耗时（ms）
    llm_ms: float             # 大模型解析耗时（ms）
    should_exit: bool = False # 用户说出“结束抓取/退出”等口令时置 True


# ==================== 2. 语音与大模型解析核心类 ====================

class VoiceCommandModule:
    """
    职责：
    - 语音模式：按住空格键说话、松开自动识别（带音量检查和自动增益），再交本地 Ollama 校验解析；
    - 键盘模式：直接调用 parse_text(文字) 进行解析。
    """

    def __init__(self, lab2_dir: Path, voice_cfg: dict[str, Any], enable_mic: bool = True):
        # ---------- (1) 复用实验二代码 ----------
        self.lab2_dir = Path(lab2_dir).resolve()
        if str(self.lab2_dir) not in sys.path:
            sys.path.insert(0, str(self.lab2_dir))

        from instruction_utils import check_ollama_service
        from step4_2_langchain import parse_instruction_langchain

        self._parse_llm = parse_instruction_langchain
        self.llm_model = str(voice_cfg.get("llm_model", "qwen3.5:0.8b"))
        self.ollama_url = str(voice_cfg.get("ollama_url", "http://127.0.0.1:11434"))
        self.whisper_size = str(voice_cfg.get("whisper_model", "medium"))
        self.min_audio_peak = float(voice_cfg.get("min_audio_peak", 0.001))
        self._whisper = None

        # Windows 全局按键状态查询句柄（0x20 为空格键），终端与 IDE 内均可直接响应按住空格
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self._user32.GetAsyncKeyState.restype = ctypes.c_short

        # ---------- (2) 检查 Ollama 服务 & 按需加载 Whisper ----------
        ok, msg = check_ollama_service(base_url=self.ollama_url, model=self.llm_model)
        print(f"[语音/LLM] {'就绪' if ok else '警告'}: {msg}")
        if enable_mic:
            self._load_whisper()

    def _space_is_down(self) -> bool:
        """检查当前空格键是否处于按下状态。"""
        return bool(self._user32.GetAsyncKeyState(0x20) & 0x8000)

    def _load_whisper(self) -> None:
        """从 lab02/models 加载本地离线 Whisper 模型（CPU + int8 量化）。"""
        from faster_whisper import WhisperModel

        model_dir = self.lab2_dir / "models" / f"faster-whisper-{self.whisper_size}"
        print(f"[语音/LLM] 加载本地 Whisper: {model_dir}")
        self._whisper = WhisperModel(str(model_dir), device="cpu", compute_type="int8", local_files_only=True)
        print("[语音/LLM] Whisper 加载完成")

    # ==================== 3. 按住空格录音与指令解析流程 ====================

    def record_once(self, sample_rate: int = 16000) -> tuple[str, float]:
        """
        按住空格键录音，松开后自动归一化增益并转写为中文。
        数据流：按住空格 -> 16kHz float32 录音 -> 音量检查与自动增益 -> Whisper -> (中文, 耗时ms)
        """
        if self._whisper is None:
            self._load_whisper()

        import sounddevice as sd

        # 1. 先等待上一次按压完全松开，避免残留按键触发新一轮录音
        while self._space_is_down():
            time.sleep(0.02)

        print("[语音] 按住空格键说话，松开后自动识别（随时按 ESC 退出）...", flush=True)
        while not self._space_is_down():
            time.sleep(0.015)

        # 2. 按住空格期间循环采集音频块（单块 20ms，最长 10 秒防溢出）
        frames: list[np.ndarray] = []
        with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", blocksize=320) as stream:
            print("[语音] 录音中...", flush=True)
            while self._space_is_down():
                block, overflow = stream.read(320)
                if overflow or len(frames) >= 500:
                    print("[语音] 录音溢出或超过 10 秒，本次取消，请松开空格。")
                    return "", 0.0
                frames.append(block[:, 0].copy())

        if len(frames) < 12:  # 约 0.24 秒以下视为误触
            print("[语音] 录音太短，本次取消。")
            return "", 0.0

        # 3. 音量峰值校验与自动增益（小声说话也能清晰识别，同时过滤纯环境底噪）
        t0 = time.perf_counter()
        audio = np.concatenate(frames)
        peak = float(np.max(np.abs(audio)))
        if not np.isfinite(audio).all() or peak < self.min_audio_peak:
            print("[语音] 声音太小，本轮跳过。")
            return "", (time.perf_counter() - t0) * 1000.0

        gain = min(4.0, max(1.0, 0.8 / peak))
        audio = np.clip(audio * gain, -1.0, 1.0)

        # 4. 送入 Whisper 中文转写（启用 VAD 自动裁掉静音段）
        print("[语音] 正在识别...", flush=True)
        segments, _ = self._whisper.transcribe(
            audio,
            language="zh",
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        text = "".join(seg.text for seg in segments).strip()
        return text, (time.perf_counter() - t0) * 1000.0

    def parse_text(self, text: str, voice_ms: float = 0.0) -> VoiceParseResult:
        """
        将自然语言文本解析为抓取类别（规则安全预检 + 本地 Ollama 双重确认）。
        数据流：原文 -> 去标点繁转简 -> 退出/否定/单色预检 -> Ollama 解析 -> 交叉校验返回
        """
        # 1. 清洗标点并将 Whisper 偶发输出的繁体字统一转简体
        clean = re.sub(r"[\s，,。！!.、]+", "", text).translate(
            str.maketrans("紅綠藍黃塊積夾無別", "红绿蓝黄块积夹无别")
        )

        # 2. 语音退出口令直接结束循环
        if clean in EXIT_COMMANDS:
            return VoiceParseResult(text, "exit", None, voice_ms, 0.0, should_exit=True)

        # 3. 规则安全预检：含否定词、同时提到多种颜色、或完全未提颜色时直接拦截，不让小模型瞎猜
        mentioned_colors = set(clean) & set("红绿蓝黄")
        if len(mentioned_colors) != 1 or any(w in clean for w in NEGATIVE_WORDS):
            return VoiceParseResult(text, "none", None, voice_ms, 0.0)

        # 4. 调用实验二的本地 Ollama/LangChain 进行结构化语义确认
        t0 = time.perf_counter()
        raw_json = self._parse_llm(text, model=self.llm_model, base_url=self.ollama_url)
        llm_ms = (time.perf_counter() - t0) * 1000.0

        try:
            grab_key = str(json.loads(raw_json).get("grab", "none")).strip().lower()
        except Exception:
            grab_key = "none"

        # 5. 交叉校验：大模型给出的颜色必须与原话中唯一提到的颜色一致，防止幻觉误抓
        target_class = GRAB_TO_YOLO_CLASS.get(grab_key)
        expected_class = CN_CHAR_TO_CLASS[next(iter(mentioned_colors))]
        if target_class != expected_class:
            return VoiceParseResult(text, "none", None, voice_ms, llm_ms)

        return VoiceParseResult(text, grab_key, target_class, voice_ms, llm_ms)

    def get_command_from_voice(self) -> VoiceParseResult:
        """语音模式完整入口：按住空格录音转文字 -> 大模型解析。"""
        text, voice_ms = self.record_once()
        if not text:
            return VoiceParseResult("", "none", None, voice_ms, 0.0)
        return self.parse_text(text, voice_ms=voice_ms)
