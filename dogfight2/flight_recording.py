"""实时演示共用的录制目录和模型标识。"""

from datetime import datetime
import hashlib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def create_recording_dir(root):
    output = root / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    return output


def checkpoint_info(path):
    try:
        label = path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        label = path.name
    return {"path": label, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
