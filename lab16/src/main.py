"""
总控程序：把 4 个独立模块按“听指令 -> 找方块 -> 算坐标 -> 抓方块”串联成完整闭环。

模块分工一览：
  1. voice_module.py     : 按住空格语音/键盘文字 -> 规则预检 + 本地 Ollama -> 目标类别名 (如 red_cube)
  2. vision_module.py    : Gemini 2L 采图 + YOLO26-Seg + 桌面/顶面 3D 几何中心定位
  3. transform_module.py : 结合手眼矩阵 T_base_cam -> 锁定抓握高度 (-75 mm) 与悬停点 (-40 mm) + 防撞检查
  4. robot_client.py     : TCP 服务端发 6 维坐标给 Coboπ (仅允许目标机器人 IP 连入)
"""

from __future__ import annotations

import argparse
import csv
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import yaml
from pynput import keyboard

from robot_client import RobotSocketServer
from transform_module import HandEyeTransformer
from vision_module import VisionLocalizer
from voice_module import CLASS_CN_NAME, VoiceCommandModule

# 项目根目录（即 lab16/）
ROOT = Path(__file__).resolve().parent.parent

# ==================== 1. 实验日志记录与统计工具 ====================

# results/grasp_log.csv 的列头：完整记录坐标、四段耗时与成败，供报告直接做统计表
LOG_HEADERS = [
    "timestamp", "mode", "command_text", "target_class", "confidence",
    "cam_x_mm", "cam_y_mm", "cam_z_mm", "base_x_mm", "base_y_mm", "base_z_mm",
    "voice_ms", "llm_ms", "vision_ms", "robot_ms", "total_ms",
    "robot_reply", "grasp_success", "note",
]


def append_log(csv_path: Path, **fields) -> None:
    """将单次抓取（无论成功或失败）追加记录到 grasp_log.csv 中。"""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not csv_path.is_file()
    with csv_path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_HEADERS)
        if is_new:
            writer.writeheader()
        writer.writerow({k: fields.get(k, "") for k in LOG_HEADERS})


def print_summary(csv_path: Path) -> None:
    """退出程序时自动汇总四色方块的抓取成功率与平均单次耗时。"""
    if not csv_path.is_file():
        return
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("grasp_success") in ("1", "0")]
    if not rows:
        return

    print("\n================ 抓取测试统计汇总 ================")
    for cls, cn in CLASS_CN_NAME.items():
        sub = [r for r in rows if r.get("target_class") == cls]
        if sub:
            ok = sum(r["grasp_success"] == "1" for r in sub)
            avg_s = sum(float(r["total_ms"]) for r in sub) / len(sub) / 1000.0
            print(f"  {cn} ({cls:<11}): {ok}/{len(sub)} ({100.0 * ok / len(sub):.1f}%) | 平均耗时 {avg_s:.2f} s")

    total_ok = sum(r["grasp_success"] == "1" for r in rows)
    print(f"  总计: {total_ok}/{len(rows)} ({100.0 * total_ok / len(rows):.1f}%)")
    print("==================================================")


# ==================== 2. 主控初始化与闭环调度 ====================

def main() -> None:
    # ---------- (1) 环境与配置加载 ----------
    # 统一切换工作目录到 lab16/，无论从哪个路径启动，config/ 和 results/ 相对路径都准确无误
    os.chdir(ROOT)

    # 支持 2 个常用调试开关：--text（键盘代替麦克风）、--dry-run（只算坐标不发真机）
    parser = argparse.ArgumentParser(description="Lab16: 具身智能综合抓取主控系统")
    parser.add_argument("--text", action="store_true", help="用键盘输入代替麦克风语音")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", dest="dry_run", action="store_true", help="只算坐标，不发给机器人（默认）")
    mode_group.add_argument("--execute", dest="dry_run", action="store_false", help="允许向已配置的控制器发送位姿")
    parser.set_defaults(dry_run=True)
    args = parser.parse_args()

    with Path("config/system_config.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    log_csv = Path("results/grasp_log.csv")
    mode = f"{'text' if args.text else 'voice'}_{'dry' if args.dry_run else 'robot'}"

    # ---------- (2) 按顺序初始化四大模块 ----------
    # 先加载手眼矩阵并检查安全锁：如果还没标定完成且未加 --dry-run，直接退出防止误撞机
    transformer = HandEyeTransformer(Path(paths["hand_eye_file"]), cfg["grasp"])
    if not transformer.calibrated and not args.dry_run:
        parser.exit(2, "hand_eye.yaml 尚未确认 calibrated: true，请先 --dry-run 核对坐标。\n")

    voice = VoiceCommandModule(Path(paths["lab2_dir"]), cfg["voice"], enable_mic=not args.text)
    # 将 T_base_cam 传入视觉模块，供“桌面高度基准 + 30 mm 顶面几何中心”算法直接分离桌面与顶面
    vision = VisionLocalizer(
        Path(paths["lab11_model"]),
        Path(paths["lab12_dir"]),
        cfg["camera"],
        cfg["vision"],
        T_base_cam=transformer.T_base_cam,
    )
    robot = RobotSocketServer(cfg["robot"], dry_run=args.dry_run)

    # 统一资源回收函数（用锁保证只执行一次，避免主线程与 ESC 监听线程重复关闭）
    cleanup_lock = threading.Lock()
    cleaned_up = False

    def cleanup() -> None:
        nonlocal cleaned_up
        with cleanup_lock:
            if cleaned_up:
                return
            cleaned_up = True
            robot.close()
            vision.close()
            print_summary(log_csv)

    # 后台监听 ESC 键：无论处于语音等待、录音还是键盘输入状态，按 ESC 立即安全清理并退出
    def on_key_press(key) -> None:
        if key == keyboard.Key.esc:
            print("\n检测到 ESC 键，正在安全释放资源并退出...")
            cleanup()
            os._exit(0)

    esc_listener = keyboard.Listener(on_press=on_key_press)
    esc_listener.daemon = True
    esc_listener.start()

    print(f"\n系统就绪（模式: {mode}），等待抓取指令（随时按 ESC 键退出，语音说“结束抓取/退出”也可退出）。\n")

    # ---------- (3) 主闭环循环：每收到一条指令完整执行 4 步 ----------
    try:
        while True:
            t_start = time.perf_counter()

            # 【步骤 1：语音/文字 -> 目标类别】
            # 键盘模式直接解析输入文字；语音模式按住空格键说话，松开后自动识别。
            if args.text:
                cmd = input("请输入抓取指令（如“请抓取红色方块”，按 ESC 退出）: ").strip()
                if not cmd:
                    continue
                v_res = voice.parse_text(cmd)
            else:
                v_res = voice.get_command_from_voice()
                if not v_res.raw_text:
                    continue

            # 说出“结束抓取 / 退出”等语音口令时优雅结束循环
            if v_res.should_exit:
                print(f"[1/4 指令解析] 收到退出口令 '{v_res.raw_text}'，准备退出系统...")
                break

            print(f"[1/4 指令解析] '{v_res.raw_text}' -> {v_res.target_class} (语音 {v_res.voice_ms:.0f} ms / LLM {v_res.llm_ms:.0f} ms)")
            # 否定指令（如“不要抓蓝色方块”）、多色冲突或无关指令返回 None，直接跳过本轮
            if v_res.target_class is None:
                print("[提示] 否定指令、未指明唯一颜色或与模型校验不一致，本次不抓取。\n")
                continue

            # 【步骤 2：相机采图 + YOLO 分割 + 桌面/顶面 3D 几何定位】
            # 无论是否定位成功，都保存一张带掩膜和准星的图到 results/，方便事后复盘定位质量。
            det = vision.locate_target(v_res.target_class)
            Path("results").mkdir(exist_ok=True)
            if det.annotated_image is not None:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(f"results/detect_{stamp}_{v_res.target_class}.png", det.annotated_image)

            # 容错兜底：若目标被遮挡、尺寸不合 30 mm、同色多块或深度缺失，记录原因并等待下一条指令
            if not det.found:
                print(f"[2/4 视觉定位失败] {det.message}，请调整方块位置后重试。\n")
                append_log(
                    log_csv,
                    timestamp=datetime.now().isoformat(timespec="seconds"),
                    mode=mode,
                    command_text=v_res.raw_text,
                    target_class=v_res.target_class,
                    confidence=f"{det.confidence:.4f}",
                    voice_ms=f"{v_res.voice_ms:.1f}",
                    llm_ms=f"{v_res.llm_ms:.1f}",
                    vision_ms=f"{det.vision_ms:.1f}",
                    robot_ms="0.0",
                    total_ms=f"{(time.perf_counter() - t_start) * 1000.0:.1f}",
                    robot_reply="SKIPPED",
                    grasp_success="0",
                    note=det.message,
                )
                continue

            cx, cy, cz = det.cam_xyz_mm
            print(f"[2/4 视觉定位] {CLASS_CN_NAME[det.target_class]} conf={det.confidence:.3f}, 顶面点数={det.valid_points}, 相机顶面=({cx:.1f}, {cy:.1f}, {cz:.1f}) mm ({det.vision_ms:.0f} ms)")

            # 【步骤 3：手眼坐标合成与防撞限位检查】
            # 直接复用顶面几何算出的基座系中心 det.base_xyz_mm，锁定抓取 Z=-75 mm、悬停 Z=-40 mm。
            tf = transformer.compute_grasp_pose(det.cam_xyz_mm, base_xyz_mm=det.base_xyz_mm)
            bx, by, bz = tf.grasp_xyz_mm
            print(f"[3/4 坐标变换] 基座中心=({tf.base_raw_xyz_mm[0]:.1f}, {tf.base_raw_xyz_mm[1]:.1f}, {tf.base_raw_xyz_mm[2]:.1f}) mm -> 抓取=({bx:.1f}, {by:.1f}, {bz:.1f}) mm | {tf.message}")
            if not tf.is_safe:
                print(f"[安全拦截] {tf.message}，已取消发送！\n")
                continue

            # 【步骤 4：Socket 下发悬停坐标给 Coboπ -> 记录实验日志】
            # 默认发送正上方 35 mm 的悬停点 (X, Y, -40)，Coboπ 直线到位后再相对下降 -35 mm 抓紧。
            send_xyz = tf.approach_xyz_mm if cfg["robot"].get("send_approach_pose", True) else tf.grasp_xyz_mm
            print(f"           下发悬停坐标=({send_xyz[0]:.1f}, {send_xyz[1]:.1f}, {send_xyz[2]:.1f}) mm")
            resp = robot.send_pose(send_xyz, tf.rpy_deg)
            total_ms = (time.perf_counter() - t_start) * 1000.0
            print(f"[4/4 机器人执行] {'成功' if resp.success else '失败'} | 状态='{resp.reply}' | 通信 {resp.robot_ms:.0f} ms | 总耗时 {total_ms / 1000.0:.2f} s")

            # 真机模式下等待机械臂抓放完毕，由操作员确认是否抓稳再进入下一轮，避免连续误发
            grasp_ok = "1" if resp.success else "0"
            note = ""
            if not args.dry_run:
                ans = input("请等机械臂抓完并回到待机位后确认结果 [y=成功 / n=失败 / 回车默认]: ").strip().lower()
                if ans == "y":
                    grasp_ok = "1"
                elif ans == "n":
                    grasp_ok = "0"
                    note = input("简记失败原因（可直接回车跳过）: ").strip()

            append_log(
                log_csv,
                timestamp=datetime.now().isoformat(timespec="seconds"),
                mode=mode,
                command_text=v_res.raw_text,
                target_class=det.target_class,
                confidence=f"{det.confidence:.4f}",
                cam_x_mm=f"{cx:.2f}",
                cam_y_mm=f"{cy:.2f}",
                cam_z_mm=f"{cz:.2f}",
                base_x_mm=f"{bx:.2f}",
                base_y_mm=f"{by:.2f}",
                base_z_mm=f"{bz:.2f}",
                voice_ms=f"{v_res.voice_ms:.1f}",
                llm_ms=f"{v_res.llm_ms:.1f}",
                vision_ms=f"{det.vision_ms:.1f}",
                robot_ms=f"{resp.robot_ms:.1f}",
                total_ms=f"{total_ms:.1f}",
                robot_reply=resp.reply,
                grasp_success=grasp_ok,
                note=note,
            )
            print()

    except KeyboardInterrupt:
        print("\n收到中断信号，正在退出...")
    finally:
        # ---------- (4) 退出清理：无论正常退出还是报错中断，确保释放端口与相机 ----------
        esc_listener.stop()
        cleanup()


if __name__ == "__main__":
    main()
