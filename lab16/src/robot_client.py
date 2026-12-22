"""模块 4：节卡机器人 Socket TCP 服务端（对接 Coboπ SOCKET 1，支持 IP 过滤、断线检测与无阻塞发坐标）。"""

from __future__ import annotations

import select
import socket
import time
from dataclasses import dataclass
from typing import Any


# ==================== 1. 数据结构与报文格式化 ====================

@dataclass
class RobotResponse:
    """单次机械臂通信的结果汇总（交给 main.py 打印状态并写入日志）。"""

    success: bool    # 坐标是否成功下发（开启 wait_for_ack 时还要求收到完成关键字）
    reply: str       # 发送结果（SENT_OK / DRY_RUN_OK / 机器人回传文本 / 异常说明）
    robot_ms: float  # 本次 Socket 通信耗时（ms）
    payload: str     # 实际发给 Coboπ 的 6 维坐标字符串


def format_pose_payload(
    xyz_mm: tuple[float, float, float],
    rpy_deg: tuple[float, float, float],
) -> str:
    """
    把 6 维位姿格式化为紧凑 ASCII 字符串（如 '100,20,50,0,0,0'）：
    去掉小数末尾多余的 0 和 '-0'，直接适配 Coboπ 的“字符串转换为数组”积木。
    """
    parts: list[str] = []
    for val in (*xyz_mm, *rpy_deg):
        s = f"{float(val):.2f}".rstrip("0").rstrip(".")
        parts.append("0" if s in ("", "-0") else s)
    return ",".join(parts)


# ==================== 2. TCP 服务端通信类 ====================

class RobotSocketServer:
    """
    网络角色说明：
    节卡 Coboπ 图形化编程里的“打开 SOCKET 1”积木是 TCP 客户端，需要主动连接电脑 IP:5000；
    因此这里把 PC 端写成 TCP 服务端（监听本机 5000 端口），负责校验节卡 IP、检测断线并下发坐标。
    """

    def __init__(self, robot_cfg: dict[str, Any], dry_run: bool = True):
        self.host = str(robot_cfg.get("host", "127.0.0.1"))
        self.robot_ip = str(robot_cfg.get("robot_ip", "127.0.0.1")).strip()
        self.port = int(robot_cfg.get("port", 5000))
        self.connect_timeout_s = float(robot_cfg.get("connect_timeout_s", 30.0))
        self.recv_timeout_s = float(robot_cfg.get("recv_timeout_s", 30.0))
        self.wait_for_ack = bool(robot_cfg.get("wait_for_ack", False))
        self.ack_keywords = [str(k).upper() for k in robot_cfg.get("ack_keywords", ["DONE", "OK", "SUCCESS"])]
        self.dry_run = dry_run

        # 区分两个 socket 对象：
        # - _server：守在 5000 端口监听新连接（总机）
        # - _conn  ：节卡控制柜连进来后的专属通信通道（通话线）
        self._server: socket.socket | None = None
        self._conn: socket.socket | None = None

        # 空跑模式（--dry-run）不占用端口；真机模式启动时立即开始监听，方便 Coboπ 随时连入
        if not self.dry_run:
            self._start_server()

    def _start_server(self) -> None:
        """创建 TCP 监听套接字并绑定端口。"""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # SO_REUSEADDR 允许程序关闭后立刻重启复用同一端口，避免 Windows 报端口被占用
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(1)
        self._server = srv
        ip_hint = f"（仅允许 {self.robot_ip} 连入）" if self.robot_ip else ""
        print(f"[机器人] 已监听 {self.host}:{self.port}{ip_hint}，请在 Coboπ 启动程序连接本机")

    def _check_connection(self, conn: socket.socket) -> bool:
        """
        无阻塞探测当前 TCP 连接是否仍然存活，并一次性排空接收缓冲区里的回显字节。
        Coboπ 程序在 1s 循环里每次收完后会立刻回显 position，循环排空可避免长时待机缓冲区堆积；
        若 Coboπ 停止或重启了程序，recv() 会立即返回空字节 b''，提前发现断线并重连。
        """
        try:
            while True:
                readable, _, _ = select.select([conn], [], [], 0.0)
                if not readable:
                    return True
                data = conn.recv(4096)
                if not data:
                    return False
        except OSError:
            return False

    def _get_conn(self) -> socket.socket:
        """获取与节卡机器人的有效连接：先验活旧连接，已断开或未连入则阻塞等待指定 IP 接入。"""
        if self._conn is not None:
            if self._check_connection(self._conn):
                return self._conn
            print("[机器人] 检测到旧连接已断开，等待节卡重新连入...")
            self._drop_conn()

        assert self._server is not None
        print(f"[机器人] 等待节卡机器人连入端口 {self.port}...")
        deadline = time.monotonic() + self.connect_timeout_s

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise socket.timeout(f"等待 {self.connect_timeout_s:.0f} s 仍未收到节卡机器人连接")

            self._server.settimeout(remaining)
            conn, addr = self._server.accept()
            # 若配置了 robot_ip，拒绝局域网内其他设备的误连，避免坐标发错对象
            if self.robot_ip and addr[0] != self.robot_ip:
                print(f"[机器人] 已忽略非目标 IP 连接: {addr[0]}:{addr[1]}（期望 {self.robot_ip}）")
                conn.close()
                continue

            self._conn = conn
            print(f"[机器人] 节卡已连接: {addr[0]}:{addr[1]}")
            return conn

    def _drop_conn(self) -> None:
        """关闭失效的客户端连接，置空后下次发送时会自动重新等待 Coboπ 接入。"""
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None

    # ==================== 3. 坐标下发与可选完成握手 ====================

    def send_pose(self, xyz_mm: tuple[float, float, float], rpy_deg: tuple[float, float, float]) -> RobotResponse:
        """
        将 6 维位姿打包发送给 Coboπ：
        - wait_for_ack=False（默认，匹配真机实测）：发完立即返回，由操作员观察动作完成后再按空格；
        - wait_for_ack=True ：阻塞等待 Coboπ 回传 DONE/OK/SUCCESS。
        """
        # ---------- 第 1 步：生成紧凑 6 维坐标报文 ----------
        payload = format_pose_payload(xyz_mm, rpy_deg)
        t0 = time.perf_counter()

        # 空跑模式：只打印将要发的报文，不触碰真实机械臂，用于安全核对坐标
        if self.dry_run:
            print(f"[机器人-模拟] 将发送 -> {payload}")
            return RobotResponse(True, "DRY_RUN_OK", 0.0, payload)

        try:
            # ---------- 第 2 步：验活并下发坐标（断线自动重连一次） ----------
            conn = self._get_conn()
            try:
                conn.settimeout(5.0)
                conn.sendall(payload.encode("ascii"))
            except OSError:
                # 若发送瞬间对端恰好重启了程序，丢弃旧连接并重新等待接通后补发一次
                self._drop_conn()
                conn = self._get_conn()
                conn.settimeout(5.0)
                conn.sendall(payload.encode("ascii"))

            # ---------- 第 3 步：按配置决定是否等待 Coboπ 回传完成信号 ----------
            if not self.wait_for_ack:
                elapsed = (time.perf_counter() - t0) * 1000.0
                print(f"[机器人] 已下发坐标: {payload}（请等待机械臂完成抓放并回到接收状态）")
                return RobotResponse(True, "SENT_OK", elapsed, payload)

            print(f"[机器人] 已下发坐标: {payload}，等待执行完成回复...")
            conn.settimeout(self.recv_timeout_s)
            reply = conn.recv(1024).decode("utf-8", errors="ignore").strip()
            elapsed = (time.perf_counter() - t0) * 1000.0
            if not reply:
                self._drop_conn()
                return RobotResponse(False, "机器人断开连接", elapsed, payload)

            ok = any(kw in reply.upper() for kw in self.ack_keywords)
            return RobotResponse(ok, reply, elapsed, payload)

        except (socket.timeout, OSError) as exc:
            self._drop_conn()
            return RobotResponse(False, f"通信异常: {exc}", (time.perf_counter() - t0) * 1000.0, payload)

    def close(self) -> None:
        """程序退出时释放所有 Socket 资源，防止 5000 端口残留占用。"""
        self._drop_conn()
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
            self._server = None
