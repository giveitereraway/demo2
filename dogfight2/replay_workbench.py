"""在 DogFight 2 原生窗口中显示 ACMI 回放与实时飞行。"""

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import subprocess
from time import perf_counter

import harfang as hg

from dogfight2.f16_livery import apply_f16_livery, resolve_track_liveries
from dogfight2.live_flight_client import LiveFlightClient
from dogfight2.replay_clock import ReplayClock


APP_NAME = "人机协同训练仿真平台"
REPO_ROOT = Path(__file__).resolve().parents[1]
AIRCRAFT_ASSET = "machines/f16/F16_rigged.scn"
HIDDEN_MODEL_PARTS = ("dummy", "slot", "col_shape", "pilot_head", "pilot_body", "pilote_head", "pilote_body")
SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)
MODES = ("ACMI Replay", "Single-aircraft demo", "Two-aircraft demo", "Human vs AI")
DUAL_SIDES = ("Red", "Blue")
DUAL_VIEWS = ("Follow red", "Follow blue", "Both aircraft")
DUAL_MODEL_DIRECTORY = REPO_ROOT / "scripts" / "results" / "SingleCombat" / "1v1" / "NoWeapon" / "Selfplay"
HUMAN_SIDES = ("Red (You)", "Blue (AI)")
PILOT_KEYS = ((hg.K_D, hg.K_A), (hg.K_S, hg.K_W), (hg.K_E, hg.K_Q), (hg.K_R, hg.K_F))
NO_KEYS = (0, 0, 0, 0)
FLIGHT_STAGES = {
    "level_hold": "Level hold", "turn_and_climb": "Turn and climb",
    "reverse_turn_and_slow": "Reverse turn and slow", "recover_level": "Recover level flight",
    "manual": "Manual targets",
}
FLIGHT_AXES = (("Heading (deg)", 1.0), ("Altitude (m)", 25.0), ("Forward speed (m/s)", 1.0))


class OpenFileName(ctypes.Structure):
    _fields_ = [
        ("lStructSize", wintypes.DWORD), ("hwndOwner", wintypes.HWND),
        ("hInstance", wintypes.HINSTANCE), ("lpstrFilter", wintypes.LPCWSTR),
        ("lpstrCustomFilter", wintypes.LPWSTR), ("nMaxCustFilter", wintypes.DWORD),
        ("nFilterIndex", wintypes.DWORD), ("lpstrFile", wintypes.LPWSTR),
        ("nMaxFile", wintypes.DWORD), ("lpstrFileTitle", wintypes.LPWSTR),
        ("nMaxFileTitle", wintypes.DWORD), ("lpstrInitialDir", wintypes.LPCWSTR),
        ("lpstrTitle", wintypes.LPCWSTR), ("Flags", wintypes.DWORD),
        ("nFileOffset", wintypes.WORD), ("nFileExtension", wintypes.WORD),
        ("lpstrDefExt", wintypes.LPCWSTR), ("lCustData", wintypes.LPARAM),
        ("lpfnHook", ctypes.c_void_p), ("lpTemplateName", wintypes.LPCWSTR),
        ("pvReserved", ctypes.c_void_p), ("dwReserved", wintypes.DWORD),
        ("FlagsEx", wintypes.DWORD),
    ]


def choose_file(directory, title, label, pattern):
    """使用 Windows 的 Unicode 文件选择器，保留中文和带空格的路径。"""
    user32 = ctypes.windll.user32
    user32.GetActiveWindow.restype = wintypes.HWND
    pick = ctypes.windll.comdlg32.GetOpenFileNameW
    pick.argtypes = [ctypes.POINTER(OpenFileName)]
    pick.restype = wintypes.BOOL
    filename = ctypes.create_unicode_buffer(32768)
    filters = ctypes.create_unicode_buffer(f"{label} ({pattern})\0{pattern}\0")
    dialog = OpenFileName()
    dialog.lStructSize = ctypes.sizeof(OpenFileName)
    dialog.hwndOwner = user32.GetActiveWindow()
    dialog.lpstrFilter = ctypes.cast(filters, wintypes.LPCWSTR)
    dialog.nFilterIndex = 1
    dialog.lpstrFile = ctypes.cast(filename, wintypes.LPWSTR)
    dialog.nMaxFile = len(filename)
    dialog.lpstrInitialDir = str(directory)
    dialog.lpstrTitle = title
    # Explorer 风格，文件和目录必须存在，保持 DogFight 2 的资源工作目录。
    dialog.Flags = 0x80000 | 0x1000 | 0x800 | 0x8
    if pick(ctypes.byref(dialog)):
        return Path(filename.value)
    error = ctypes.windll.comdlg32.CommDlgExtendedError()
    if error:
        raise OSError(f"Windows file picker error 0x{error:04x}")
    return None


def read_acmi(python, path):
    result = subprocess.run(
        [python, "-B", "-X", "utf8", "-m", "dogfight2.acmi_replay_data", str(path)],
        cwd=REPO_ROOT, capture_output=True, encoding="utf-8", errors="replace",
        creationflags=subprocess.CREATE_NO_WINDOW, check=False, timeout=30,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or "ACMI parser failed")
    return json.loads(result.stdout)


def pose_sample(position, rotation):
    w, x, y, z = rotation
    return hg.Vec3(*position), hg.Quaternion(x, y, z, w)


def blend_pose(first, second, fraction):
    position, rotation = first
    next_position, next_rotation = second
    return position + (next_position - position) * fraction, hg.Slerp(rotation, next_rotation, fraction)


def interpolate_live_pose(frame, previous, fraction):
    pose = pose_sample(frame["position"], frame["rotation"])
    if previous is not None:
        pose = blend_pose(pose_sample(previous["position"], previous["rotation"]), pose, fraction)
    position, rotation = pose
    return position, hg.ToMatrix3(rotation)


class Track:
    def __init__(self, data):
        self.color = data["color"]
        self.label = data["id"] + (" / " + self.color if self.color else "")
        self.times = data["times"]
        self.positions = data["positions"]
        self.rotations = data["rotations"]

    def pose_at(self, timestamp):
        upper = bisect_right(self.times, timestamp)
        lower = max(0, upper - 1)
        position, rotation = pose_sample(self.positions[lower], self.rotations[lower])
        if 0 < upper < len(self.times):
            fraction = (timestamp - self.times[lower]) / (self.times[upper] - self.times[lower])
            position, rotation = blend_pose(
                (position, rotation), pose_sample(self.positions[upper], self.rotations[upper]), fraction,
            )
        return position, hg.ToMatrix3(rotation)


class ReplayWorkbench:
    def __init__(self, main, python, initial_acmi):
        self.main = main
        self.python = python
        self.initial_acmi = initial_acmi
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.pending_path = None
        self.path = None
        self.error = ""
        self.clock = ReplayClock(0.0)
        self.tracks = []
        self.nodes = []
        self.recordings = []
        self.recording = 0
        self.follow = 0
        self.scrubbing = False
        self.last_frame = perf_counter()
        self.mode = 0
        self.live = LiveFlightClient(python, "dogfight2.heading_live")
        self.model_path = None
        self.target_draft = None
        self.dual = LiveFlightClient(python, "dogfight2.dual_live")
        self.dual_models = [None, None]
        self.dual_opponent = 0
        self.dual_view = 0
        self.human = LiveFlightClient(python, "dogfight2.human_live", streaming=True)
        self.human_model = None
        self.human_view = 0
        self.human_paused = False
        self.human_wait_release = False
        self.human_request = None

    def start(self):
        hg.SetWindowTitle(self.main.win, APP_NAME)
        self.main.scene.SetCurrentCamera(self.main.camera)
        if self.initial_acmi is not None:
            self.open(self.initial_acmi)
        return self.update

    def close(self):
        self.live.stop()
        self.dual.stop()
        self.human.stop()
        self.executor.shutdown(wait=True)

    def open(self, path):
        self.clock.playing = False
        self.error = ""
        self.pending_path = path
        self.pending = self.executor.submit(read_acmi, self.python, path)

    def finish_open(self):
        if self.pending is None or not self.pending.done():
            return
        future, self.pending = self.pending, None
        try:
            recordings = [[Track(data) for data in tracks] for tracks in future.result()]
            self.select_recording(recordings, 0)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.report_error(error)
            return

        self.path = self.pending_path
        print(f"ACMI: {self.path.name} | {len(self.tracks)} aircraft | "
              f"{self.clock.duration:.2f} s | {len(recordings)} recording(s)", flush=True)

    def select_recording(self, recordings, index):
        tracks = recordings[index]
        if self.mode == 0:
            liveries = resolve_track_liveries([track.color for track in tracks])
            self.replace_aircraft([track.label for track in tracks], liveries)
        self.recordings, self.recording = recordings, index
        self.tracks = tracks
        self.clock = ReplayClock(max(track.times[-1] for track in tracks))
        self.follow = 0
        self.scrubbing = False

    def replace_aircraft(self, labels, liveries=None):
        scene = self.main.scene
        if liveries is None:
            liveries = ["blue"] * len(labels)
        nodes = []
        for label, livery in zip(labels, liveries):
            node, loaded = hg.CreateInstanceFromAssets(
                scene, hg.Mat4.Identity, AIRCRAFT_ASSET,
                self.main.pl_resources, hg.GetForwardPipelineInfo(),
            )
            nodes.append(node)
            if not loaded:
                for new_node in nodes:
                    scene.DestroyNode(new_node)
                scene.GarbageCollect()
                raise ValueError("Could not load the DogFight 2 aircraft model.")
            node.SetName(label)
            # 参考 DogFight 2 的飞机初始化，隐藏模型中的定位网格和碰撞框。
            parts = node.GetInstanceSceneView().GetNodes(scene)
            for part_index in range(parts.size()):
                part = parts.at(part_index)
                if part.HasObject() and any(name in part.GetName() for name in HIDDEN_MODEL_PARTS):
                    part.RemoveObject()
            # 用本仓库内置的无标志蓝/红中性涂装覆盖原版 F-16 贴图。
            apply_f16_livery(scene, node, self.main.pl_resources, livery)
        for node in self.nodes:
            scene.DestroyNode(node)
        scene.GarbageCollect()
        self.nodes = nodes

    def select_mode(self, mode):
        labels = [track.label for track in self.tracks] if mode == 0 else []
        liveries = resolve_track_liveries([track.color for track in self.tracks]) if mode == 0 else []
        self.replace_aircraft(labels, liveries)
        self.live.stop()
        self.dual.stop()
        self.human.stop()
        self.clock.playing = False
        self.scrubbing = False
        self.mode = mode

    def report_error(self, error):
        # 发行包内置 ImGui 字体只覆盖拉丁字符，终端保留完整的中文解析详情。
        detail = str(error).splitlines()[-1] if str(error) else type(error).__name__
        self.error = detail if detail.isascii() else "Could not open ACMI. Check the terminal for details."
        print(f"无法打开 ACMI：{error}", flush=True)

    def draw_replay_controls(self):
        if self.pending is not None:
            hg.ImGuiText("Loading ACMI...")
        elif hg.ImGuiButton("Open ACMI..."):
            self.clock.playing = False
            try:
                path = choose_file(self.path.parent if self.path else REPO_ROOT, "打开 ACMI 轨迹", "ACMI 轨迹", "*.acmi")
            except OSError as error:
                self.report_error(error)
            else:
                if path is not None:
                    self.open(path)
            self.last_frame = perf_counter()

        if self.path is not None:
            hg.ImGuiTextWrapped(self.path.name if self.path.name.isascii() else "ACMI file loaded")
            hg.ImGuiPushItemWidth(200)
            if len(self.recordings) > 1:
                episodes = [f"{index + 1} / {len(self.recordings)}" for index in range(len(self.recordings))]
                changed, index = hg.ImGuiCombo("Recording", self.recording, episodes)
                if changed:
                    try:
                        self.select_recording(self.recordings, index)
                    except ValueError as error:
                        self.report_error(error)
            labels = [track.label for track in self.tracks]
            _, self.follow = hg.ImGuiCombo("Follow aircraft", self.follow, labels)
            hg.ImGuiPopItemWidth()
        if self.error:
            hg.ImGuiTextWrapped(self.error)

    def draw_live_controls(self):
        live = self.live
        if live.active:
            if not live.finishing and hg.ImGuiButton("Stop flight"):
                if live.frame is None:
                    live.stop()
                else:
                    live.finish(perf_counter())
        else:
            if hg.ImGuiButton("Select model..."):
                directory = REPO_ROOT / "scripts" / "results" / "SingleControl" / "1" / "heading"
                if self.model_path is not None:
                    directory = self.model_path.parent
                try:
                    path = choose_file(directory if directory.is_dir() else REPO_ROOT,
                                       "选择单机飞控模型", "飞控模型权重", "*.pt")
                except OSError as error:
                    live.notice = str(error)
                else:
                    if path is not None:
                        self.model_path = path
                        self.target_draft = None
                        live.frame = live.previous = None
                        live.notice = None
                        self.replace_aircraft([])
            if self.model_path is not None:
                hg.ImGuiSameLine()
                if hg.ImGuiButton("Run preset"):
                    self.target_draft = None
                    try:
                        live.start([self.model_path], perf_counter())
                    except OSError as error:
                        live.notice = str(error)
        if self.model_path is not None:
            label = f"{self.model_path.parent.name} / {self.model_path.name}"
            hg.ImGuiTextWrapped(label.encode("ascii", "replace").decode("ascii"))

        frame = live.frame
        if frame is not None:
            status = FLIGHT_STAGES[frame["stage"]]
            reason = frame["end_reason"]
            if live.finishing:
                status = "Saving recording..."
            elif reason == "preset_complete":
                status = "Preset complete"
            elif reason == "stopped" or not live.active and reason is None:
                status = "Stopped"
            elif reason is not None:
                status = f"Stopped ({reason.replace('_', ' ')})"
            hg.ImGuiText(f"{status}   |   {frame['time']:6.1f} s")
            hg.ImGuiSeparator()
            hg.ImGuiText(f"{'Axis':<20} {'Target':>8} {'Current':>8} {'Error':>8}")
            for (axis, _), target, current, error in zip(FLIGHT_AXES, frame["target"], frame["current"], frame["error"]):
                hg.ImGuiText(f"{axis:<20} {target:8.2f} {current:8.2f} {error:+8.2f}")
            if live.active and not live.finishing:
                self.draw_target_editor(frame)
            elif not live.active and hg.ImGuiButton("Replay this flight"):
                self.select_mode(0)
                self.open(Path(frame["recording"]))
        elif live.active:
            hg.ImGuiText("Loading flight model...")

        if live.notice:
            detail = live.notice.replace("–", "-")
            hg.ImGuiTextWrapped(detail if detail.isascii() else "Flight could not continue. See terminal details.")

    def draw_target_editor(self, frame):
        hg.ImGuiSeparator()
        values = list(frame["target"] if self.target_draft is None else self.target_draft)
        hg.ImGuiPushItemWidth(150)
        for index, (axis, step) in enumerate(FLIGHT_AXES):
            changed, values[index] = hg.ImGuiInputFloat(axis + "##target", values[index], step, step * 10, 2)
            if changed:
                self.target_draft = values
        hg.ImGuiPopItemWidth()
        if hg.ImGuiButton("Apply targets"):
            self.live.on_next_step({"targets": values})
            self.target_draft = None
        if frame["stage"] == "manual":
            hg.ImGuiSameLine()
            if hg.ImGuiButton("Resume preset"):
                self.live.on_next_step({"resume_preset": True})
                self.target_draft = None

    def draw_dual_setup(self):
        changed, self.dual_opponent = hg.ImGuiCombo("Blue opponent", self.dual_opponent, ("Model", "Rule baseline"))
        for index, side in enumerate(DUAL_SIDES[:2 - self.dual_opponent]):
            model = self.dual_models[index]
            if hg.ImGuiButton(f"Select {side.lower()} model..."):
                initial = model.parent if model is not None else DUAL_MODEL_DIRECTORY
                title = "选择红方端到端权重" if index == 0 else "选择蓝方端到端权重"
                try:
                    path = choose_file(initial if initial.is_dir() else REPO_ROOT, title, "模型权重", "*.pt")
                except OSError as error:
                    self.dual.notice = str(error)
                else:
                    if path is not None:
                        self.dual_models[index] = model = path
                        changed = True
            if model is not None:
                hg.ImGuiSameLine()
                hg.ImGuiTextWrapped(model.name.encode("ascii", "replace").decode("ascii"))
        if changed:
            self.dual.frame = self.dual.previous = self.dual.notice = None
            self.replace_aircraft([])

        red, blue = self.dual_models
        if red is not None and (self.dual_opponent == 1 or blue is not None) and hg.ImGuiButton("Run match"):
            arguments = [red] if self.dual_opponent else [red, "--blue-model", blue]
            try:
                self.dual.start(arguments, perf_counter())
            except OSError as error:
                self.dual.notice = str(error)

    def draw_dual_controls(self):
        if self.dual.active:
            if hg.ImGuiButton("Stop match"):
                self.dual.stop()
        else:
            self.draw_dual_setup()

        self.dual_view = self.draw_match_status(self.dual, self.dual_view, DUAL_SIDES)

    def draw_human_controls(self):
        if self.human.active:
            if hg.ImGuiButton("Stop match"):
                self.human.stop()
            if self.human.active and self.human.frame is not None:
                hg.ImGuiSameLine()
                if hg.ImGuiButton("Resume (P)" if self.human_paused else "Pause (P)"):
                    self.human_paused = not self.human_paused
        else:
            if hg.ImGuiButton("Select blue model..."):
                model = self.human_model or self.dual_models[1] or self.dual_models[0]
                directory = model.parent if model is not None else DUAL_MODEL_DIRECTORY
                try:
                    path = choose_file(directory if directory.is_dir() else REPO_ROOT,
                                       "选择蓝方端到端权重", "模型权重", "*.pt")
                except OSError as error:
                    self.human.notice = str(error)
                else:
                    if path is not None:
                        self.human_model = path
                        self.human.frame = self.human.previous = self.human.notice = None
                        self.replace_aircraft([])
            if self.human_model is not None and hg.ImGuiButton("Run match"):
                try:
                    self.human.start([self.human_model], perf_counter())
                except OSError as error:
                    self.human.notice = str(error)
                else:
                    self.human_view = 0
                    self.human_paused = False
                    self.human_wait_release = True
                    self.human_request = None

        if self.human_model is not None:
            name = self.human_model.name.encode("ascii", "replace").decode("ascii")
            hg.ImGuiTextWrapped(f"Blue model   {name}")
        hg.ImGuiText("W/S Pitch up/down     A/D Roll left/right")
        hg.ImGuiText("Q/E Yaw left/right    R/F Throttle up/down")
        self.human_view = self.draw_match_status(self.human, self.human_view, HUMAN_SIDES, self.human_paused)
        if self.mode == 3 and self.human.frame is not None:
            roll, pitch, yaw, throttle = self.human.frame["pilot"]
            pitch = 0.0 - pitch
            if not self.human.active or self.human_paused:
                roll = pitch = yaw = 0.0
            hg.ImGuiText(f"Roll {roll:+.2f}  Pitch {pitch:+.2f}  Yaw {yaw:+.2f}  Throttle {throttle * 100:.0f}/100")

    def update_pilot_input(self):
        if not self.human.active or self.human.frame is None:
            return
        keyboard = self.main.keyboard
        if not hg.WindowHasFocus(self.main.win):
            self.human_paused = True
        elif keyboard.Pressed(hg.K_P):
            self.human_paused = not self.human_paused

        keys = NO_KEYS
        if self.human_paused:
            self.human_wait_release = True
        else:
            pressed = [(keyboard.Down(positive), keyboard.Down(negative)) for positive, negative in PILOT_KEYS]
            if self.human_wait_release:
                self.human_wait_release = any(positive or negative for positive, negative in pressed)
            if not self.human_wait_release:
                keys = tuple(int(positive) - int(negative) for positive, negative in pressed)

        request = {"keys": keys, "paused": self.human_paused}
        if request != self.human_request and self.human.send(request):
            self.human_request = request

    def draw_match_status(self, client, view, labels, paused=False):
        frame = client.frame
        if frame is not None:
            hg.ImGuiSeparator()
            if client.active:
                status = "Paused" if paused else "Running"
            else:
                status = "Finished" if frame["end_reason"] else "Stopped"
            hg.ImGuiText(f"{status}  |  {frame['time']:.1f} s  |  Separation {frame['distance'] / 1000:.2f} km")
            _, view = hg.ImGuiCombo("Camera", view, DUAL_VIEWS)
            hg.ImGuiText(f"{'Side':<11} {'Heading':>9} {'Altitude':>10} {'Speed':>9}   State")
            for side, plane in zip(labels, frame["aircraft"]):
                state = "Flying" if plane["alive"] else "Ended"
                hg.ImGuiText(f"{side:<11} {plane['heading']:8.1f}d {plane['altitude']:9.0f}m "
                             f"{plane['speed']:6.1f}m/s   {state}")
            if frame["score"] is not None:
                red_score = frame["score"]
                hg.ImGuiText(f"Scene score   Red {red_score:.3f}   Blue {1 - red_score:.3f}")
            if not client.active and hg.ImGuiButton("Replay this match"):
                self.select_mode(0)
                self.open(Path(frame["recording"]))
        elif client.active:
            hg.ImGuiText("Loading match...")

        if client.notice:
            detail = client.notice
            hg.ImGuiTextWrapped(detail if detail.isascii() else "Match could not continue. See terminal details.")
        return view

    def draw_controls(self):
        hg.ImGuiSetNextWindowPos(hg.Vec2(16, 16), hg.ImGuiCond_Always)
        hg.ImGuiSetNextWindowSize(hg.Vec2(530 if self.mode else 420, 0), hg.ImGuiCond_Always)
        flags = hg.ImGuiWindowFlags_NoMove | hg.ImGuiWindowFlags_NoResize | hg.ImGuiWindowFlags_NoSavedSettings
        visible, _ = hg.ImGuiBegin("Simulation controls", True, flags | hg.ImGuiWindowFlags_NoTitleBar)
        try:
            if visible:
                hg.ImGuiSetWindowFontScale(1.4)
                hg.ImGuiPushItemWidth(245)
                changed, mode = hg.ImGuiCombo("Mode", self.mode, MODES)
                hg.ImGuiPopItemWidth()
                if changed:
                    try:
                        self.select_mode(mode)
                    except ValueError as error:
                        self.report_error(error)
                if self.mode == 0:
                    self.draw_replay_controls()
                elif self.mode == 1:
                    self.draw_live_controls()
                elif self.mode == 2:
                    self.draw_dual_controls()
                else:
                    self.draw_human_controls()
        finally:
            hg.ImGuiEnd()

        if self.mode != 0 or not self.tracks:
            return

        hg.ImGuiSetNextWindowPos(hg.Vec2(16, self.main.resolution.y - 104), hg.ImGuiCond_Always)
        hg.ImGuiSetNextWindowSize(hg.Vec2(self.main.resolution.x - 32, 88), hg.ImGuiCond_Always)
        visible, _ = hg.ImGuiBegin("Playback", True, flags | hg.ImGuiWindowFlags_NoTitleBar)
        try:
            if visible:
                hg.ImGuiSetWindowFontScale(1.4)
                if self.clock.duration > 0:
                    if hg.ImGuiButton("Pause" if self.clock.playing else "Play", hg.Vec2(72, 0)):
                        self.clock.toggle()
                    hg.ImGuiSameLine()
                    hg.ImGuiPushItemWidth(72)
                    _, speed = hg.ImGuiCombo("Speed", SPEEDS.index(self.clock.speed), [f"{s:g}x" for s in SPEEDS])
                    self.clock.speed = SPEEDS[speed]
                    hg.ImGuiPopItemWidth()
                    hg.ImGuiSameLine()
                hg.ImGuiText(f"{self.clock.position:7.2f} / {self.clock.duration:.2f} s")
                if self.clock.duration > 0:
                    hg.ImGuiPushItemWidth(-1)
                    changed, position = hg.ImGuiSliderFloat(
                        "##timeline", self.clock.position, 0.0, self.clock.duration, "%.2f s",
                    )
                    self.scrubbing = hg.ImGuiIsItemActive()
                    hg.ImGuiPopItemWidth()
                    if changed:
                        self.clock.seek(position)
        finally:
            hg.ImGuiEnd()

    def place_aircraft_and_camera(self, now):
        if self.mode == 1:
            self.place_live_aircraft(now)
            return
        if self.mode == 2:
            self.place_dual_aircraft(self.dual, self.dual_view, now)
            return
        if self.mode == 3:
            self.place_dual_aircraft(self.human, self.human_view, now)
            return
        for index, (track, node) in enumerate(zip(self.tracks, self.nodes)):
            position, rotation = track.pose_at(self.clock.position)
            node.GetTransform().SetWorld(hg.TransformationMat4(position, rotation))
            if index == self.follow:
                self.place_camera(position, rotation)

    def place_live_aircraft(self, now):
        frame = self.live.frame
        if frame is None:
            return
        if not self.nodes:
            try:
                self.replace_aircraft(["A0100"], ["blue"])
            except ValueError as error:
                self.live.stop()
                self.live.frame = None
                self.live.notice = str(error)
                return
        fraction = min(1.0, (now - self.live.received_at) / frame["interval"])
        position, rotation = interpolate_live_pose(frame, self.live.previous, fraction)
        self.nodes[0].GetTransform().SetWorld(hg.TransformationMat4(position, rotation))
        self.place_camera(position, rotation)

    def place_dual_aircraft(self, client, view, now):
        frame = client.frame
        if frame is None:
            return
        if not self.nodes:
            try:
                self.replace_aircraft(DUAL_SIDES, ("red", "blue"))
            except ValueError as error:
                client.stop()
                client.frame = None
                client.notice = str(error)
                return
        fraction = min(1.0, (now - client.received_at) / frame["interval"])
        previous = client.previous["aircraft"] if client.previous else (None, None)
        poses = [interpolate_live_pose(plane, last, fraction) for plane, last in zip(frame["aircraft"], previous)]
        for node, (position, rotation) in zip(self.nodes, poses):
            node.GetTransform().SetWorld(hg.TransformationMat4(position, rotation))
        if view < 2:
            self.place_camera(*poses[view])
        else:
            self.place_overview(poses[0][0], poses[1][0])

    def place_overview(self, first, second):
        from overlays import Overlays

        center = (first + second) * 0.5
        delta = second - first
        side = hg.Vec3(delta.z, 0.0, -delta.x)
        direction = hg.Normalize(side) if hg.Len(side) > 0.01 else hg.Vec3(0.0, 0.0, 1.0)
        separation = hg.Len(delta)
        eye = center + direction * max(50.0, separation * 1.3) + hg.Vec3(0, max(20.0, separation * 0.5), 0)
        look = hg.Mat3LookAt(center - eye, hg.Vec3.Up)
        self.main.camera.GetTransform().SetWorld(hg.TransformationMat4(eye, look))
        colors = (hg.Color(1.0, 0.4, 0.35), hg.Color(0.43, 0.75, 1.0))
        for side, position, color in zip(DUAL_SIDES, (first, second), colors):
            Overlays.add_text2D_from_3D_position(side, position, hg.Vec2(0.012, 0.016), 0.019, color)

    def place_camera(self, position, rotation):
        forward = hg.GetZ(rotation)
        horizontal = hg.Vec3(forward.x, 0, forward.z)
        if hg.Len(horizontal) < 0.01:
            # 机头接近垂直时，从飞机的横向轴恢复水平参考方向。
            right = hg.GetX(rotation)
            horizontal = hg.Vec3(-right.z, 0, right.x)
        direction = hg.Normalize(horizontal)
        side = hg.Vec3(direction.z, 0, -direction.x)
        eye = position - direction * 39.0 + side * 13.0 + hg.Vec3(0, 10.0, 0)
        look = hg.Mat3LookAt(position - eye, hg.Vec3.Up)
        self.main.camera.GetTransform().SetWorld(hg.TransformationMat4(eye, look))

    def update(self):
        main = self.main
        if not hg.IsWindowOpen(main.win) or (self.mode == 0 and main.keyboard.Pressed(hg.K_Escape)):
            main.flag_exit = True
            return

        real_dt = hg.TickClock()
        now = perf_counter()
        if not self.scrubbing:
            self.clock.advance(now - self.last_frame)
        self.last_frame = now
        self.finish_open()
        self.live.poll(now)
        self.dual.poll(now)
        self.human.poll(now)

        hg.ImGuiBeginFrame(int(main.resolution.x), int(main.resolution.y), real_dt, hg.ReadMouse(), hg.ReadKeyboard())
        self.draw_controls()
        self.update_pilot_input()
        self.place_aircraft_and_camera(now)
        hg.SceneUpdateSystems(main.scene, main.clocks, real_dt)
        main.render_frame()
        hg.ImGuiEndFrame(255)
        hg.Frame()
        main.clear_display_lists()


def install_workbench(python, initial_acmi):
    import states
    from master import Main

    workbench = ReplayWorkbench(Main, python, initial_acmi)
    states.init_menu_state = workbench.start
    Main.update = workbench.update
    return workbench
