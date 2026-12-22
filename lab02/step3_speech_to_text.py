"""
实验二 步骤3：基于 faster-whisper 的实时语音转文字工具。
按住空格键录音，松开自动识别为中文并复制到剪贴板，按 ESC 键退出。
"""

from __future__ import annotations

# ---------------- 1. 导入程序要用的“工具包” ----------------
import os              # 用来读写系统环境变量（比如设置国内下载镜像地址）
import sys             # 用来控制终端输出（实现同一行动态刷新录音秒数）
import time            # 用来计时（算录音录了多少秒、让主循环稍微休息）
import threading       # “多线程”工具：让录音/识别在后台跑，不会卡死键盘监听
import argparse        # 用来解析命令行参数（比如 --model small）
from pathlib import Path     # 用来拼接本地模型文件夹路径
from typing import TYPE_CHECKING

import numpy as np            # 数学与数组工具：把一段段录音数据拼成一整条音频，并做格式/采样率转换
import sounddevice as sd      # 麦克风录音工具：负责打开电脑麦克风采集声音
from pynput import keyboard   # 键盘监听工具：感知你什么时候按下/松开空格键、什么时候按 ESC

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

try:
    import pyperclip          # 剪贴板工具（可选）：把识别出来的文字自动 Ctrl+C 复制好
    HAS_PYPERCLIP = True
except ImportError:
    # 如果电脑没装 pyperclip，也不让程序报错，只是跳过自动复制功能
    HAS_PYPERCLIP = False


# ---------------- 2. 核心配置参数 ----------------
# Whisper 标准音频输入格式：
SAMPLE_RATE = 16000     # 采样率 16000Hz
CHANNELS = 1            # 单声道
DTYPE = "int16"         # 16位整型

MIN_DURATION_SEC = 0.5  # 最短有效录音时长（秒）

# 可选模型档位：tiny / base / small / medium / large
DEFAULT_MODEL = "medium"


class RealTimeSpeechRecognizer:
    """把“按键控制 + 麦克风录音 + 语音识别”打包在一起的控制器。"""

    def __init__(self, model_size: str = "tiny", copy_to_clipboard: bool = True):
        # 记录用户选用的模型名称，以及是否启用“识别后自动复制到剪贴板”
        self.model_size = model_size
        self.copy_to_clipboard = copy_to_clipboard and HAS_PYPERCLIP

        self.lock = threading.Lock()
        self.is_recording = False
        self.is_processing = False
        self.should_exit = threading.Event()

        self.audio_chunks: list[np.ndarray] = []
        self.record_start_time: float = 0.0
        self.record_sr: int = SAMPLE_RATE
        self.record_error: str | None = None
        self.record_done_event = threading.Event()
        self.record_done_event.set()

        self.model: WhisperModel | None = None    # 用来存放加载进内存的 Whisper 模型对象

    @staticmethod
    def _select_hf_endpoint() -> str:
        """默认从官方源加载，允许用户指定自己的模型源。"""
        return os.environ.get("HF_ENDPOINT", "").strip() or "https://huggingface.co"

    def load_model(self) -> None:
        """
        第1步：加载指定的 Whisper 语音识别模型（默认 medium）。
        使用 CPU + int8 量化（压缩计算精度，让普通电脑不用显卡也能跑得动）。
        优先直接加载“实验二/models/faster-whisper-xxx”本地离线模型（完全不走网络）；
        只有本地目录不存在时，才会尝试从系统缓存或网络下载。
        """
        # 1. 先检查项目目录里是不是已经放好了本地离线模型
        local_model_dir = Path(__file__).resolve().parent / "models" / f"faster-whisper-{self.model_size}"
        if (local_model_dir / "model.bin").is_file() and (local_model_dir / "config.json").is_file():
            from faster_whisper import WhisperModel

            print(f"正在加载本地离线模型 [{self.model_size}]: {local_model_dir}")
            self.model = WhisperModel(
                str(local_model_dir),
                device="cpu",
                compute_type="int8",
                local_files_only=True,  # 纯本地加载，绝不联网
            )
            print("语音识别模型加载完成！")
            return

        # 2. 如果本地 models/ 目录里还没有，再尝试 HuggingFace 本地缓存或联网下载
        os.environ["HF_ENDPOINT"] = self._select_hf_endpoint()
        from faster_whisper import WhisperModel

        print(f"正在加载语音识别模型 [{self.model_size}] (device=cpu, compute_type=int8)...")
        self.model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        print("语音识别模型加载完成！")

    def check_microphone(self) -> None:
        """
        第2步：查询并打印电脑当前默认的麦克风名称，方便确认有没有选错录音设备。
        """
        try:
            default_in = sd.query_devices(kind="input")
            print(f"当前麦克风设备: {default_in.get('name', '未知设备')}")
            self.record_sr = int(default_in.get("default_samplerate", SAMPLE_RATE))
        except Exception as exc:
            print(f"⚠️ 查询麦克风设备失败: {exc}")

    def _record_worker(self) -> None:
        """
        【后台录音线程】只在你按住空格键期间运行：
        打开麦克风 -> 一块一块读声音存进列表 -> 同一行刷新录音秒数 -> 松开空格后自动关掉麦克风。
        """
        actual_sr = SAMPLE_RATE
        try:
            try:
                # 优先直接按 Whisper 要求的 16000Hz 打开麦克风
                stream = sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    channels=CHANNELS,
                    dtype=DTYPE,
                    blocksize=1024,  # 每次读取 1024 个采样点（约 0.064 秒一小段）
                )
            except Exception:
                # 少数声卡驱动不支持直接 16000Hz，那就先用它默认的采样率（比如 48000Hz）录，后面再转换
                default_in = sd.query_devices(kind="input")
                actual_sr = int(default_in.get("default_samplerate", 48000))
                stream = sd.InputStream(
                    samplerate=actual_sr,
                    channels=CHANNELS,
                    dtype=DTYPE,
                    blocksize=1024,
                )

            self.record_sr = actual_sr
            # with stream 确保无论发生什么情况，松开按键或出错后都会自动把麦克风释放掉
            with stream:
                while self.is_recording and not self.should_exit.is_set():
                    data, _overflowed = stream.read(1024)  # 从麦克风读出一小段声音
                    if len(data) > 0:
                        self.audio_chunks.append(data.copy())

                    # 计算已经录了多少秒，用 \r 回到行首覆盖打印，实现“同一行动态刷新”
                    elapsed = time.time() - self.record_start_time
                    sys.stdout.write(f"\r正在录音... {elapsed:.1f}秒")
                    sys.stdout.flush()
        except Exception as exc:
            # 把麦克风报错记下来，等主逻辑打印给用户看
            self.record_error = str(exc)
        finally:
            self.record_done_event.set()

    def start_recording(self) -> None:
        """当你按下 [空格键] 时触发：准备缓冲区并启动后台录音线程。"""
        with self.lock:
            # 注意：Windows 长按空格键会连续不停地触发“按下”事件；
            # 如果已经在录音了、或上一句还没识别完、或上次录音还没收尾，就直接忽略重复触发
            if self.is_recording or self.is_processing or not self.record_done_event.is_set():
                return
            self.audio_chunks = []            # 清空上一次的音频碎片
            self.record_error = None
            self.record_start_time = time.time()
            self.is_recording = True
            self.record_done_event.clear()

        # 启动独立后台线程去录音，不卡住键盘监听
        threading.Thread(target=self._record_worker, daemon=True).start()

    def stop_recording_and_transcribe(self) -> None:
        """当你松开 [空格键] 时触发：停止录音、整理音频格式，并交给模型识别。"""
        with self.lock:
            if not self.is_recording:
                return
            self.is_recording = False
            wall_duration = time.time() - self.record_start_time

        # 最多等 1 秒，让后台录音线程把最后一小块声音读完并关闭麦克风
        finished = self.record_done_event.wait(timeout=1.0)
        chunks = list(self.audio_chunks)
        self.audio_chunks = []
        record_sr = self.record_sr
        record_error = self.record_error

        # --- 情况 A：麦克风驱动卡死超时 ---
        if not finished:
            sys.stdout.write(f"\r录音结束，时长: {wall_duration:.1f}秒（麦克风读取超时）        \n")
            sys.stdout.flush()
            print("⚠️ 提示: 请检查是否还有旧的终端程序未退出占用麦克风，或系统默认麦克风是否异常。\n")
            return

        # --- 情况 B：打开或读取麦克风时报错 ---
        if record_error:
            sys.stdout.write(f"\r录音结束，时长: {wall_duration:.1f}秒（录音出错）        \n")
            sys.stdout.flush()
            print(f"⚠️ 麦克风错误: {record_error}\n")
            return

        # --- 情况 C：什么音频数据都没收到 ---
        if not chunks:
            sys.stdout.write(f"\r录音结束，时长: {wall_duration:.1f}秒（未采集到音频）        \n")
            sys.stdout.flush()
            return

        # 把很多小段声音碎片首尾拼接成一整条一维数组（16bit 整数）
        audio_int16 = np.concatenate(chunks, axis=0).reshape(-1)

        # 如果刚才声卡是用别的采样率（比如 48000Hz）录的，这里线性插值压缩重采样成标准的 16000Hz
        if record_sr != SAMPLE_RATE and len(audio_int16) > 0:
            target_len = int(len(audio_int16) * SAMPLE_RATE / record_sr)
            x_old = np.linspace(0.0, 1.0, len(audio_int16), endpoint=False)
            x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
            audio_int16 = np.interp(x_new, x_old, audio_int16.astype(np.float32)).astype(np.int16)

        # 用“总采样点数 / 每秒采样点数”算出精确录音时长
        actual_duration = len(audio_int16) / SAMPLE_RATE

        sys.stdout.write(f"\r录音结束，时长: {actual_duration:.1f}秒          \n")
        sys.stdout.flush()

        # 过滤掉小于 0.5 秒的短录音，防止误触空格键浪费时间识别
        if actual_duration < MIN_DURATION_SEC:
            print(f"录音时长小于 {MIN_DURATION_SEC} 秒，已忽略本次录音。\n")
            return

        # 把识别任务丢到后台线程里执行，这样识别期间程序依然响应键盘（比如你想按 ESC 退出）
        threading.Thread(
            target=self._transcribe_worker,
            args=(audio_int16,),
            daemon=True,
        ).start()

    def _transcribe_worker(self, audio_int16: np.ndarray) -> None:
        """
        【后台识别线程】把录到的音频转换成模型需要的格式，送进 faster-whisper 识别成中文。
        """
        with self.lock:
            self.is_processing = True

        try:
            print(f"正在识别... [模型: {self.model_size}]")

            # 16位整数范围是 -32768 ~ 32767，除以 32768.0 缩放到 [-1.0, 1.0] 的小数（float32），这是 Whisper 要求的输入格式
            audio_float32 = audio_int16.astype(np.float32) / 32768.0

            # 调用模型开始转写：
            segments, _info = self.model.transcribe(
                audio_float32,
                language="zh",                     # 强制按中文识别
                condition_on_previous_text=False,  # 每次独立识别，不被上一句话带偏
                vad_filter=True,                   # 开启语音活动检测（VAD）：自动过滤纯静音/背景噪音，降低乱识别
                vad_parameters={
                    "min_silence_duration_ms": 500, # 超过 0.5 秒的静音才切分
                    "speech_pad_ms": 200,           # 说话前后多保留 0.2 秒缓冲，防止把第一个字/最后一个字切掉
                },
                beam_size=5,                       # 束搜索宽度：同时对比 5 条候选路径选最合理的一句
            )

            # 模型会返回一段段句子片段，把它们拼成完整的一句话
            text = "".join(seg.text.strip() for seg in segments).strip()

            if not text:
                print("识别结果: （未检测到有效语音）\n")
                return

            self.on_recognized_text(text)
        except Exception as exc:
            print(f"语音识别失败: {exc}\n")
        finally:
            # 不管识别成功还是失败，最后都要把“正在识别”标记复位，否则后面按空格录不了音
            with self.lock:
                self.is_processing = False

    def on_recognized_text(self, text: str) -> None:
        """
        识别出文字后的默认处理逻辑：打印结果并复制到剪贴板。
        步骤5（全流程整合）会重写这个方法，把识别出来的文字继续交给本地大模型解析。
        """
        print(f"识别结果: {text}")
        if self.copy_to_clipboard:
            try:
                pyperclip.copy(text)
                print("已复制到剪贴板")
            except Exception as exc:
                print(f"复制到剪贴板失败: {exc}")
        print()

    # ---------------- 3. 键盘回调函数（有按键动作时由 pynput 自动调用） ----------------
    def _on_press(self, key) -> bool | None:
        if key == keyboard.Key.space:
            self.start_recording()
        elif key == keyboard.Key.esc:
            # 按下 ESC 时点亮退出信号，并返回 False 让键盘监听器停止工作
            self.should_exit.set()
            return False
        return None

    def _on_release(self, key) -> bool | None:
        if key == keyboard.Key.space:
            self.stop_recording_and_transcribe()
        return None

    def cleanup(self) -> None:
        """退出程序前清理资源：停掉录音并释放模型占用的内存。"""
        self.is_recording = False
        self.record_done_event.wait(timeout=1.0)
        self.model = None

    def get_banner_title(self) -> str:
        """返回启动标题（步骤5可重写为端到端系统标题）。"""
        return "实时语音识别工具 (faster-whisper)"

    def on_after_model_load(self) -> None:
        """模型和麦克风准备就绪后的额外初始化钩子（步骤5用于初始化指令解析器）。"""
        pass

    def run(self) -> None:
        """程序主流程入口：初始化 -> 提示操作方法 -> 等待按键 -> 退出清理。"""
        print("=" * 60)
        print(self.get_banner_title())
        print("=" * 60)

        self.load_model()
        self.check_microphone()
        self.on_after_model_load()

        print("\n操作说明:")
        print("  按住 [空格键] 开始说话")
        print("  松开 [空格键] 结束并自动识别")
        print("  按   [ESC]   退出程序")
        if self.copy_to_clipboard:
            print("  提示: 识别结果将自动复制到剪贴板")
        print("=" * 60 + "\n")

        # 启动全局键盘监听（就算当前鼠标没点在终端窗口里也能响应）
        listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        listener.start()
        try:
            # 主线程就在这里每隔 0.1 秒看一眼“要不要退出”，一直等到你按 ESC
            while not self.should_exit.is_set() and listener.is_alive():
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            self.should_exit.set()
            listener.stop()
            self.cleanup()
            print("\n程序已退出")


def main() -> None:
    """命令行入口：支持用 --model 指定模型大小，不传就用上面设置的 DEFAULT_MODEL。"""
    parser = argparse.ArgumentParser(description="步骤3：基于 faster-whisper 的实时语音转文字工具")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Whisper 模型大小（如 tiny, base, small, medium, large-v3；默认 {DEFAULT_MODEL}）",
    )
    parser.add_argument(
        "--no-clipboard",
        action="store_true",
        help="禁用自动复制到剪贴板",
    )
    args = parser.parse_args()

    app = RealTimeSpeechRecognizer(
        model_size=args.model,
        copy_to_clipboard=not args.no_clipboard,
    )
    app.run()


# Python 习惯写法：只有当你直接运行这个文件时，才执行 main()；如果以后被步骤5当成工具导入，就不会自动跑起来
if __name__ == "__main__":
    main()
