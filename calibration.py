import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_PROJECTOR_X = 1920
DEFAULT_PROJECTOR_Y = 0
DEFAULT_CALIB3D_JSON = "calibration_data/projector_3d_calibration.json"
DEFAULT_HOMOGRAPHY_JSON = "calibration_data/projector_homography_calibration.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run projector calibration only, then save calibration JSON.")
    parser.add_argument("--projector-x", type=int, default=DEFAULT_PROJECTOR_X, help="Projector window X position")
    parser.add_argument("--projector-y", type=int, default=DEFAULT_PROJECTOR_Y, help="Projector window Y position")
    parser.add_argument("--calib3d-json", type=str, default=DEFAULT_CALIB3D_JSON, help="Output 3D calibration JSON")
    parser.add_argument("--homography-json", type=str, default=DEFAULT_HOMOGRAPHY_JSON, help="Output homography calibration JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    main_py = Path(__file__).resolve().with_name("main.py")
    cmd = [
        sys.executable,
        str(main_py),
        "--calibrate-only",
        "--recalibrate-3d",
        "--projector-x",
        str(args.projector_x),
        "--projector-y",
        str(args.projector_y),
        "--calib3d-json",
        str(args.calib3d_json),
        "--homography-json",
        str(args.homography_json),
    ]
    raise SystemExit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
