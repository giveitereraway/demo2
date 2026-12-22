#!/usr/bin/env python
"""
用 Dogfight 2 的 Network mode 回放本项目导出的单机或双机 ACMI 轨迹。
在仓库根目录运行以下命令。
python dogfight2/replay_acmi_dogfight.py "hierarchy2_follow_hierarchy1.txt.acmi"
"""

from __future__ import annotations

import argparse
import math
import os
import socket
import sys
import time
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymap3d

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dogfight2.dogfight_client import SOCKET_TIMEOUT_SEC, DogfightClient, Pose, dogfight_quaternion


RENDER_HZ = 60
LABEL_COLORS = {
    "red": (1.0, 0.32, 0.28, 1.0),
    "blue": (0.35, 0.74, 1.0, 1.0),
}


@dataclass(frozen=True)
class ReplayTrack:
    object_id: str
    color: str
    times: np.ndarray
    poses: list[Pose]
    throttle_samples: list[tuple[float, float]]
    is_missile: bool
    removed_at: float | None
    is_explosion: bool = False
    explosion_radius: float | None = None

    def pose_at(self, timestamp: float) -> Pose:
        upper = bisect_right(self.times, timestamp)
        if upper == 0:
            return self.poses[0]
        if upper == len(self.poses):
            return self.poses[-1]
        lower = upper - 1
        fraction = (timestamp - self.times[lower]) / (self.times[upper] - self.times[lower])
        return self.poses[lower].interpolate(self.poses[upper], fraction)


def load_tracks(path: Path) -> list[ReplayTrack]:
    """读取供 Network mode 机位使用的飞机轨迹。"""
    return _load_recordings(path, allow_restarts=False, include_scene_objects=False)[0]


def load_recordings(path: Path) -> list[list[ReplayTrack]]:
    """读取飞机、导弹和爆炸事件，并按从零重新计时的位置分局。"""
    return _load_recordings(path, allow_restarts=True, include_scene_objects=True)


def _load_recordings(path: Path, *, allow_restarts: bool, include_scene_objects: bool) -> list[list[ReplayTrack]]:
    recordings = []
    samples = {}
    colors = {}
    throttles = {}
    missiles = {}
    explosions = {}
    timestamp = None
    with path.open(encoding="utf-8-sig") as source:
        if (source.readline().strip() != "FileType=text/acmi/tacview"
                or source.readline().strip() != "FileVersion=2.1"):
            raise ValueError("需要本项目导出的文本 ACMI 2.1 文件")
        for line_number, line in enumerate(source, 3):
            line = line.strip()
            try:
                if line.startswith("#"):
                    next_time = float(line[1:])
                    if allow_restarts and next_time == 0.0 and timestamp and timestamp > 0.0:
                        recordings.append(_build_tracks(samples, colors, throttles, missiles, explosions))
                        samples, colors, throttles, missiles = {}, {}, {}, {}
                        explosions = {}
                        timestamp = None
                    if not math.isfinite(next_time) or next_time < (timestamp or 0.0):
                        raise ValueError("时间戳必须是非负有限值，且按时间顺序排列")
                    timestamp = next_time
                    continue
                object_id, _, fields = line.partition(",")
                if object_id == "0" or timestamp is None:
                    continue
                if object_id.startswith("-"):
                    removed_id = object_id[1:]
                    if removed_id in missiles and missiles[removed_id] is None:
                        missiles[removed_id] = timestamp
                    continue
                properties = dict(field.split("=", 1) for field in fields.split(",") if "=" in field)
                object_types = properties.get("Type", "").casefold().split("+")
                if "explosion" in object_types:
                    if object_id not in explosions:
                        # 首次标记为爆炸的记录才是特效起点。
                        samples.pop(object_id, None)
                        explosions[object_id] = None
                elif "misc" in object_types:
                    continue
                if "missile" in object_types or properties.get("Name", "").upper().startswith("AIM-"):
                    missiles.setdefault(object_id, None)
                is_explosion = object_id in explosions
                if not include_scene_objects and (object_id in missiles or is_explosion):
                    samples.pop(object_id, None)
                    continue
                if missiles.get(object_id) is not None or (is_explosion and object_id in samples):
                    continue
                if is_explosion and "Radius" in properties:
                    try:
                        radius = float(properties["Radius"])
                    except ValueError:
                        radius = math.nan
                    if math.isfinite(radius) and radius > 0:
                        explosions[object_id] = radius
                if "Throttle" in properties:
                    try:
                        throttle = float(properties["Throttle"])
                    except ValueError:
                        throttle = math.nan
                    if math.isfinite(throttle):
                        throttles.setdefault(object_id, {})[timestamp] = throttle
                if "T" not in properties:
                    continue
                coordinates = tuple(float(value) for value in properties["T"].split("|"))
                if is_explosion and len(coordinates) == 3:
                    coordinates += (0.0, 0.0, 0.0)
                if len(coordinates) != 6 or not all(map(math.isfinite, coordinates)):
                    raise ValueError(f"对象 {object_id} 的 T 字段需要 6 个有限数值")
                lon, lat = coordinates[:2]
                if abs(lon) > 180 or abs(lat) > 90:
                    raise ValueError(f"对象 {object_id} 的经纬度超出范围")
                track = samples.setdefault(object_id, {})
                track[timestamp] = coordinates
                if "Color" in properties:
                    colors.setdefault(object_id, properties["Color"])
            except ValueError as error:
                raise ValueError(f"ACMI 第 {line_number} 行：{error}") from error

    recordings.append(_build_tracks(samples, colors, throttles, missiles, explosions))
    return recordings


def _build_tracks(samples, colors, throttles, missiles, explosions) -> list[ReplayTrack]:
    aircraft = [track for object_id, track in samples.items() if object_id not in missiles and object_id not in explosions]
    if not 1 <= len(aircraft) <= 2:
        raise ValueError(f"读到 {len(aircraft)} 条飞机轨迹。首版支持 1 条或 2 条飞机轨迹")

    # 飞机、导弹和爆炸事件共用飞机的地理原点和时间零点。
    reference_track = min(aircraft, key=lambda track: next(iter(track)))
    start_time = next(iter(reference_track))
    ref_lon, ref_lat = reference_track[start_time][:2]
    tracks = []
    for object_id, track in samples.items():
        times = np.array(list(track)) - start_time
        lon, lat, altitude, roll, pitch, yaw = np.array(list(track.values())).T
        east, north, _ = pymap3d.geodetic2enu(lat, lon, altitude, ref_lat, ref_lon, 0.0)
        positions = np.column_stack((east, altitude, north))
        velocities = np.gradient(positions, times, axis=0) if len(times) > 1 else np.zeros_like(positions)
        if not np.isfinite(velocities).all():
            raise ValueError(f"对象 {object_id} 的时间或位置无法换算为有限速度")
        rotations = [dogfight_quaternion(rpy) for rpy in np.deg2rad(np.column_stack((roll, pitch, yaw)))]
        poses = [
            Pose(position, rotation, velocity)
            for position, rotation, velocity in zip(positions, rotations, velocities)
        ]
        throttle_samples = [(time - start_time, throttle) for time, throttle in throttles.get(object_id, {}).items()]
        removed_at = missiles.get(object_id)
        tracks.append(ReplayTrack(
            object_id, colors.get(object_id, ""), times, poses, throttle_samples,
            is_missile=object_id in missiles, removed_at=None if removed_at is None else removed_at - start_time,
            is_explosion=object_id in explosions, explosion_radius=explosions.get(object_id),
        ))
    return tracks


def assign_planes(tracks: list[ReplayTrack], available: list[str]) -> list[str]:
    if len(available) < len(tracks):
        raise ValueError(f"需要 {len(tracks)} 个机位，Network mode 当前只有 {len(available)} 个")
    preferred = ["ennemy_1" if track.color.casefold() == "blue" else "ally_2" for track in tracks]
    remaining = iter(plane for plane in available if plane not in preferred)
    assigned = []
    for plane in preferred:
        assigned.append(plane if plane in available and plane not in assigned else next(remaining))
    return assigned


def replay(client: DogfightClient, tracks: list[ReplayTrack], speed: float) -> None:
    duration = max(track.times[-1] for track in tracks)
    wall_duration = float(duration) / speed
    if not math.isfinite(wall_duration):
        raise ValueError("播放倍速过小，无法计算播放时长")

    plane_ids = assign_planes(tracks, client.planes())
    for plane_id in plane_ids:
        client.plane_state(plane_id)
    for track, plane_id in zip(tracks, plane_ids):
        client.use_external_pose(plane_id)
        print(f"{track.object_id} ({track.color or '无颜色'}) → {plane_id}", flush=True)

    def send_frame(timestamp: float) -> list[Pose]:
        poses = [track.pose_at(timestamp) for track in tracks]
        for plane_id, pose in zip(plane_ids, poses):
            client.send_pose(plane_id, pose)
        return poses

    def update_scene(poses: list[Pose]) -> None:
        if len(tracks) == 2:
            # 标签以飞机的世界坐标为锚点，屏幕偏移错开两行。
            for track, pose, offset_y in zip(tracks, poses, (0.024, -0.024)):
                color = track.color.casefold()
                label = f"[{color.upper()}] {track.object_id}" if color in LABEL_COLORS else track.object_id
                client.command(
                    "DISPLAY_VECTOR", position=pose.position.tolist(), direction=[0.0, 0.0, 0.0],
                    label=label, label_offset2D=[0.012, offset_y], label_size=0.020,
                    color=LABEL_COLORS.get(color, (1.0, 1.0, 1.0, 1.0)),
                )
        client.command("UPDATE_SCENE")

    initial = send_frame(0.0)
    for plane_id, pose in zip(plane_ids, initial):
        client.confirm_pose(plane_id, pose)
    print(f"开始回放，轨迹 {duration:g} 秒，{speed:g} 倍速。按 Ctrl+C 停止。", flush=True)

    if duration > 0.0:
        try:
            client.command("SET_CLIENT_UPDATE_MODE", flag=True)
            if len(tracks) == 2:
                update_scene(initial)
            start = time.perf_counter()
            next_frame = 1
            while True:
                deadline = start + min(next_frame / RENDER_HZ, wall_duration)
                delay = deadline - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                elapsed = time.perf_counter() - start
                if elapsed >= wall_duration:
                    break
                # 两架飞机的位姿都下发后才请求游戏更新场景。
                update_scene(send_frame(elapsed * speed))
                next_frame = max(next_frame + 1, math.floor(elapsed * RENDER_HZ) + 1)
        finally:
            client.command("SET_CLIENT_UPDATE_MODE", flag=False)

        final = send_frame(duration)
        for plane_id, pose in zip(plane_ids, final):
            client.confirm_pose(plane_id, pose)

    print(f"回放完成，最后一帧 {duration:g} 秒。", flush=True)


def main() -> int:
    if sys.platform == "win32" and os.environ.get("MSYSTEM") and "PYTHONIOENCODING" not in os.environ:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acmi", type=Path, help=".acmi 或 .txt.acmi 文件路径")
    parser.add_argument("--host", help="Network mode 左上角的 IP，默认自动查找本机地址")
    parser.add_argument("--port", type=int, default=50888, help="Network mode 的端口，默认 50888")
    parser.add_argument("--speed", type=float, default=1.0, help="正数倍速，默认 1.0")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port 必须在 1–65535 之间")
    if not math.isfinite(args.speed) or args.speed <= 0.0:
        parser.error("--speed 必须为正的有限数值")

    try:
        tracks = load_tracks(args.acmi)
    except (OSError, ValueError) as error:
        print(f"无法读取 ACMI 文件 {args.acmi}\n{error}", file=sys.stderr)
        return 1

    host = args.host or "本机"
    try:
        host = args.host or socket.gethostbyname(socket.gethostname())
        with socket.create_connection((host, args.port), timeout=SOCKET_TIMEOUT_SEC) as connection:
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            client = DogfightClient(connection)
            try:
                client.command("DISABLE_LOG")
                replay(client, tracks, args.speed)
            finally:
                client.disconnect()
    except KeyboardInterrupt:
        print("回放已停止。", file=sys.stderr)
        return 130
    except OSError as error:
        print(f"Dogfight 网络连接失败（{host}:{args.port}）\n{error}\n"
              "请确认游戏已进入 Network mode，并核对窗口左上角的地址和端口。", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError, KeyError) as error:
        print(f"Dogfight 回放失败（{host}:{args.port}）\n{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
