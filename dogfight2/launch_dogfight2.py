#!/usr/bin/env python
"""
从 demo2 启动带稳镜头的 Dogfight 2。
在仓库根目录运行 python dogfight2/launch_dogfight2.py --precise-timing
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys


SCRIPT_PATH = Path(__file__).resolve()
STABLE_VIEWS = {"back", "left", "right"}


def install_stable_camera() -> None:
    import harfang as hg
    from master import Main
    from SmartCamera import SmartCamera

    original_tracking = SmartCamera.update_camera_tracking
    previous_heading = {}

    def update_tracking(self, camera, dts, noise_level=0):
        if not Main.flag_network_mode or self.current_view not in STABLE_VIEWS or self.target_node is None:
            return original_tracking(self, camera, dts, noise_level)

        aircraft_view = Main.views_carousel[Main.views_carousel_ptr]
        if not aircraft_view.startswith("Aircraft_"):
            return original_tracking(self, camera, dts, noise_level)

        target = self.target_node.GetTransform()
        position = target.GetPos()
        forward = hg.GetZ(hg.RotationMat3(target.GetRot()))
        forward.y = 0.0
        if hg.Len(forward) > 0.01:
            forward = hg.Normalize(forward)
            previous_heading[aircraft_view] = forward
        else:
            # 机头接近垂直时，沿用上一次有效的水平朝向。
            forward = previous_heading.get(aircraft_view, hg.Vec3(0, 0, 1))

        # 使用原视角的相对方位和仰角，距离与战术镜头一致。
        side = hg.Vec3(forward.z, 0.0, -forward.x)
        offset = self.track_position
        direction = side * offset.x + hg.Vec3.Up * offset.y + forward * offset.z
        camera_position = position + hg.Normalize(direction) * self.tactical_subject_distance
        rotation = hg.ToEuler(hg.Mat3LookAt(position - camera_position, hg.Vec3.Up))
        transform = camera.GetTransform()
        self.camera_move = camera_position - transform.GetPos()
        transform.SetPos(camera_position)
        transform.SetRot(rotation)
        return hg.TransformationMat4(camera_position, rotation)

    SmartCamera.update_camera_tracking = update_tracking


def launch_game(replay_python: str = None, acmi: Path = None) -> None:
    # 官方模块和资源均以安装包的 source 目录为起点。
    sys.path.insert(0, str(Path.cwd()))
    workbench = None
    if replay_python:
        from dogfight2.replay_workbench import install_workbench

        workbench = install_workbench(replay_python, acmi)
    else:
        from dogfight2.f16_livery import install_network_f16_livery

        install_stable_camera()
        install_network_f16_livery()
    entrypoint = Path("main.py").resolve()
    sys.argv = [str(entrypoint)]
    # 官方入口会从 sys.argv 中移除脚本名，按脚本入口的方式执行。
    try:
        exec(compile(entrypoint.read_bytes(), str(entrypoint), "exec"), {
            "__name__": "__main__", "__file__": str(entrypoint), "__package__": None,
        })
    finally:
        if workbench is not None:
            workbench.close()


def main() -> int:
    if sys.platform == "win32" and os.environ.get("MSYSTEM") and "PYTHONIOENCODING" not in os.environ:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    sys.path.insert(0, str(SCRIPT_PATH.parents[1]))
    if sys.argv[1:2] == ["--game-process"]:
        from dogfight2.timing import precise_timer

        parser = argparse.ArgumentParser()
        parser.add_argument("--precise-timing", action="store_true")
        parser.add_argument("--replay-python")
        parser.add_argument("--acmi", type=Path)
        args = parser.parse_args(sys.argv[2:])
        with precise_timer(enabled=args.precise_timing):
            launch_game(args.replay_python, args.acmi)
        return 0

    from project_env import load_dotenv

    load_dotenv(prefix="DOGFIGHT2_DIR")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dogfight-dir", type=Path, default=os.environ.get("DOGFIGHT2_DIR") or None,
                        help="Dogfight 2 发行包目录，默认读取 .env 中的 DOGFIGHT2_DIR")
    parser.add_argument("--precise-timing", action="store_true", help="为 Windows 游戏进程启用高精度定时")
    parser.add_argument("--replay-workbench", action="store_true", help="启动人机协同训练仿真平台")
    parser.add_argument("--acmi", type=Path, help="在仿真平台中预先打开一条 ACMI 轨迹")
    args = parser.parse_args()
    if args.dogfight_dir is None:
        parser.error("请设置 .env 中的 DOGFIGHT2_DIR，或传入 --dogfight-dir")

    installation = args.dogfight_dir.expanduser().resolve()
    game_python = installation / "bin" / "python" / "python.exe"
    source = installation / "source"
    if not game_python.is_file() or not (source / "main.py").is_file():
        parser.error("所选目录需要包含 bin/python/python.exe 和 source/main.py")

    command = [str(game_python), "-B", str(SCRIPT_PATH), "--game-process"]
    if args.precise_timing:
        command.append("--precise-timing")
    if args.replay_workbench or args.acmi is not None:
        if sys.platform != "win32":
            parser.error("仿真平台的文件选择器需要 Windows")
        command += ["--replay-python", sys.executable]
        if args.acmi is not None:
            command.extend(["--acmi", str(args.acmi.resolve())])
    return subprocess.run(command, cwd=source).returncode


if __name__ == "__main__":
    raise SystemExit(main())
