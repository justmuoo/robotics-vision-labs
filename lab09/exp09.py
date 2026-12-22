"""实验九命令行入口。四个任务也可以分别在 VS Code 中直接运行。"""

import argparse
from pathlib import Path

import cv2

from exp09_common import OUTPUT
from task1_chessboard import chessboard
from task2_circles import circles
from task3_aruco import aruco_detect, aruco_generate
from task4_plane import plane


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    for name, handler, help_text in (
        ("chessboard", chessboard, "棋盘格内角点"),
        ("circles", circles, "圆点板圆心"),
    ):
        grid = commands.add_parser(name, help=help_text)
        grid.add_argument("image", type=Path)
        grid.add_argument("cols", type=int, help="特征点列数")
        grid.add_argument("rows", type=int, help="特征点行数")
        grid.set_defaults(handler=handler)
        if name == "circles":
            grid.add_argument("--asymmetric", action="store_true", help="非对称圆点阵列")
            grid.add_argument("--light-dots", action="store_true", help="浅色圆点、深色背景")
            grid.add_argument("--min-area", type=float, default=20)
            grid.add_argument("--max-area", type=float, default=20000)

    generate = commands.add_parser("aruco-generate", help="生成带姓名和学号的 ArUco PNG")
    generate.add_argument("--name", required=True)
    generate.add_argument("--student-id", required=True)
    generate.set_defaults(handler=aruco_generate)

    detect = commands.add_parser("aruco-detect", help="从照片检测 ArUco 和四角坐标")
    detect.add_argument("image", type=Path)
    detect.set_defaults(handler=aruco_detect)

    point_cloud = commands.add_parser("plane", help="从点云提取 RANSAC 平面")
    point_cloud.add_argument("cloud", type=Path)
    point_cloud.add_argument("--unit", choices=("m", "mm"), required=True, help="输入点云的坐标单位")
    point_cloud.add_argument("--threshold-mm", type=float, default=10)
    point_cloud.add_argument("--iterations", type=int, default=1000)
    point_cloud.set_defaults(handler=plane)

    args = parser.parse_args()
    if args.command in {"chessboard", "circles"} and min(args.cols, args.rows) < 2:
        parser.error("特征点列数和行数均需至少为 2。")
    try:
        OUTPUT.mkdir(exist_ok=True)
        args.handler(args, output_folder=OUTPUT)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"实验九：{error}\n")


if __name__ == "__main__":
    main()
