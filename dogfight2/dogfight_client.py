"""Dogfight 2 Network mode 的位姿转换和 TCP 客户端。"""

from __future__ import annotations

import json
import math
import socket
import time
from dataclasses import dataclass

import numpy as np


SOCKET_TIMEOUT_SEC = 3.0


class DogfightClient:
    """按发行包 socket_lib 的四字节大端长度加 JSON 消息格式通信。"""

    def __init__(self, connection: socket.socket):
        self.connection = connection

    def _receive_exact(self, size: int) -> bytes:
        data = bytearray()
        while len(data) < size:
            chunk = self.connection.recv(size - len(data))
            if not chunk:
                raise ConnectionError("Dogfight 已断开连接")
            data.extend(chunk)
        return bytes(data)

    def _send_json(self, message) -> None:
        payload = json.dumps(message, allow_nan=False).encode("utf-8")
        self.connection.sendall(len(payload).to_bytes(4, "big") + payload)

    def command(self, command: str, *, reply: bool = False, **args):
        try:
            self._send_json({"command": command, "args": args})
            if reply:
                size = int.from_bytes(self._receive_exact(4), "big")
                if not 0 < size <= 1024 * 1024:
                    raise ConnectionError(f"Dogfight 回复的消息长度无效（{size} 字节）")
                return json.loads(self._receive_exact(size))
        except TimeoutError as error:
            raise TimeoutError(f"Dogfight 处理 {command} 超时（{SOCKET_TIMEOUT_SEC:g} 秒）") from error

    def disconnect(self) -> None:
        # 发行包将 JSON 空字符串识别为正常断开，随后会重新监听下一次连接。
        try:
            self._send_json("")
        except OSError:
            pass

    def planes(self) -> list[str]:
        return self.command("GET_PLANESLIST", reply=True)

    def plane_state(self, plane_id: str) -> dict:
        state = self.command("GET_PLANE_STATE", reply=True, plane_id=plane_id)
        if not state["active"] or state["wreck"] or state["crashed"]:
            raise RuntimeError(f"Dogfight 中的 {plane_id} 已停用或损毁，请重启 Network mode")
        return state

    def use_external_pose(self, plane_id: str) -> None:
        self.plane_state(plane_id)
        for command in ("DEACTIVATE_IA", "DEACTIVATE_AUTOPILOT", "DEACTIVATE_USER_CONTROL"):
            self.command(command, machine_id=plane_id)
        self.command("RETRACT_GEAR", plane_id=plane_id)
        self.command("SET_MACHINE_CUSTOM_PHYSICS_MODE", machine_id=plane_id, flag=True)
        state = self.command("GET_MACHINE_CUSTOM_PHYSICS_MODE", reply=True, machine_id=plane_id)
        if not state["custom_physics_mode"]:
            raise RuntimeError(f"Dogfight 未为 {plane_id} 启用外部位姿")

    def send_pose(self, plane_id: str, pose: Pose) -> None:
        self.command(
            "UPDATE_MACHINE_KINETICS", machine_id=plane_id,
            matrix=pose.matrix(), v_move=pose.velocity.tolist(),
        )

    def confirm_pose(self, plane_id: str, pose: Pose) -> dict:
        # 网络线程接收命令与渲染线程应用位姿之间可能隔一帧。
        deadline = time.perf_counter() + SOCKET_TIMEOUT_SEC
        while True:
            state = self.plane_state(plane_id)
            if (
                np.linalg.norm(np.asarray(state["position"]) - pose.position) < 1.0
                and np.linalg.norm(np.asarray(state["move_vector"]) - pose.velocity) < 1.0
            ):
                return state
            if time.perf_counter() >= deadline:
                raise RuntimeError(f"Dogfight 未应用发送给 {plane_id} 的位姿或速度")
            time.sleep(0.025)


def dogfight_quaternion(rpy: np.ndarray) -> np.ndarray:
    """将 JSBSim 的滚转、俯仰、真航向弧度转为 Dogfight 的 wxyz 四元数。"""
    cr, cp, cy = np.cos(rpy * 0.5)
    sr, sp, sy = np.sin(rpy * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    # 两侧都换基，世界 NED 到 Dogfight 为 (东, 上, 北)。
    # 换基矩阵行列式为 -1，四元数的旋转轴向量按 det(P) * P 变换。
    return np.array([w, -y, z, -x])


def slerp(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second = -second
        dot = -dot
    if dot > 0.9995:
        result = first + fraction * (second - first)
        return result / np.linalg.norm(result)
    angle = math.acos(dot)
    return (math.sin((1.0 - fraction) * angle) * first
            + math.sin(fraction * angle) * second) / math.sin(angle)


@dataclass(frozen=True)
class Pose:
    position: np.ndarray
    rotation: np.ndarray
    velocity: np.ndarray

    def matrix(self) -> list[float]:
        w, x, y, z = self.rotation
        # 服务端按列解包，最后一列为世界位置。
        return [
            1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y),
            2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x),
            2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y),
            *self.position.tolist(),
        ]

    def interpolate(self, other: Pose, fraction: float) -> Pose:
        return Pose(
            self.position + fraction * (other.position - self.position),
            slerp(self.rotation, other.rotation, fraction),
            self.velocity + fraction * (other.velocity - self.velocity),
        )
