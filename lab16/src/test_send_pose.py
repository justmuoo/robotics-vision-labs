"""单次 Socket 连通性测试工具：先运行本脚本，再在 Coboπ 启动打开 SOCKET 与接收数组积木。"""

from __future__ import annotations

import argparse
import socket
import sys


# ==================== 1. 默认网络参数与测试位姿 ====================

DEFAULT_HOST = "127.0.0.1"
DEFAULT_ROBOT_IP = "127.0.0.1"
DEFAULT_PORT = 5000                            # Coboπ SOCKET 1 目标端口



# ==================== 2. 单次监听与发送流程 ====================

def send_once(host: str, robot_ip: str, port: int, payload: str) -> None:
    """监听端口，只放行目标节卡控制柜 IP 连入并发送一条 6 维坐标字符串。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen(1)
        print(f"正在监听 {host}:{port}，等待节卡机器人 {robot_ip} 连入（按 Ctrl+C 取消）...", flush=True)

        while True:
            conn, (ip, peer_port) = server.accept()
            with conn:
                if robot_ip and ip != robot_ip:
                    print(f"已忽略非目标 IP 连接: {ip}:{peer_port}（期望 {robot_ip}）", flush=True)
                    continue

                print(f"机器人已连接: {ip}:{peer_port}")
                conn.settimeout(5.0)
                conn.sendall(payload.encode("ascii"))
                print(f"已发送 6 维坐标: {payload}，请在 Coboπ 中核对接收变量。")
                return


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab16: 节卡 Coboπ 单次 Socket 坐标发送测试")
    parser.add_argument("--host", default=DEFAULT_HOST, help="本机监听地址（默认 127.0.0.1）")
    parser.add_argument("--robot-ip", default=DEFAULT_ROBOT_IP, help="仅允许连入的节卡 IP")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP 监听端口（默认 5000）")
    parser.add_argument("--pose", required=True, help="要发送的 6 维坐标字符串")
    args = parser.parse_args()

    try:
        send_once(args.host, args.robot_ip, args.port, args.pose)
    except KeyboardInterrupt:
        print("\n已取消发送。")
    except OSError as exc:
        print(f"通信失败: {exc}")
        print(f"请检查网线连接、本机有线网卡 IP 以及端口 {args.port} 是否被其他程序占用。")
        sys.exit(1)


if __name__ == "__main__":
    main()
