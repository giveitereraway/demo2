"""把项目 ACMI 轨迹转换为 DogFight 2 运行时可直接读取的数据。"""

import argparse
import json
from pathlib import Path
import sys

from dogfight2.replay_acmi_dogfight import load_recordings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acmi", type=Path)
    args = parser.parse_args()
    try:
        recordings = load_recordings(args.acmi)
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1

    json.dump([[
        {
            "id": track.object_id,
            "color": track.color,
            "times": track.times.tolist(),
            "positions": [pose.position.tolist() for pose in track.poses],
            "rotations": [pose.rotation.tolist() for pose in track.poses],
            "throttle_samples": track.throttle_samples,
            "is_missile": track.is_missile,
            "removed_at": track.removed_at,
            "is_explosion": track.is_explosion,
            "explosion_radius": track.explosion_radius,
        }
        for track in tracks
    ] for tracks in recordings], sys.stdout, separators=(",", ":"), allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
