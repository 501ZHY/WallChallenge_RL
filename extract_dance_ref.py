"""Offline Video-to-6-Channel Reference Extractor (MediaPipe Pose).

Converts any real MP4 video of '闪身步' (Flash Side-Step) or '狗熊哆嗦毛'
(Bear Shake) into a quantized 6-channel reference sequence JSON that plugs
directly into `wall_config.json` and `train_wall_grpo.py`.

Usage (on Mac or 5070 Ti after `pip install mediapipe opencv-python`):
  python extract_dance_ref.py --video shanshenbu.mp4 --name shanshenbu --beat-dt 0.20 --out refs/shanshenbu_ref.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List

import numpy as np


def quantize_value(val: float, bins: List[float]) -> int:
    diffs = [abs(val - b) for b in bins]
    return int(np.argmin(diffs))


def extract_from_video(video_path: Path, beat_dt: float, max_beats: int = 24) -> List[List[int]]:
    import cv2  # type: ignore
    import mediapipe as mp  # type: ignore

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_stride = max(1, int(round(fps * beat_dt)))

    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1)
    raw_frames = []
    idx = 0
    while cap.isOpened() and len(raw_frames) < max_beats:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_stride == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                raw_frames.append(lm)
        idx += 1
    cap.release()
    pose.close()

    if not raw_frames:
        raise RuntimeError("No human pose detected in video.")

    # Baseline neutral hip center from first frame (preserve horizontal displacement!)
    base_hip_x = 0.5 * (raw_frames[0][23].x + raw_frames[0][24].x)
    base_hip_y = 0.5 * (raw_frames[0][23].y + raw_frames[0][24].y)
    base_torso = max(0.08, abs(base_hip_y - 0.5 * (raw_frames[0][11].y + raw_frames[0][12].y)))

    seq: List[List[int]] = []
    for lm in raw_frames:
        l_sh, r_sh = lm[11], lm[12]
        l_wr, r_wr = lm[15], lm[16]
        l_hip, r_hip = lm[23], lm[24]

        hip_x = 0.5 * (l_hip.x + r_hip.x)
        hip_y = 0.5 * (l_hip.y + r_hip.y)
        sh_x = 0.5 * (l_sh.x + r_sh.x)
        sh_y = 0.5 * (l_sh.y + r_sh.y)

        # ch0: horizontal hip shift normalized by torso height
        dx_m = ((hip_x - base_hip_x) / base_torso) * 0.55
        ch0 = quantize_value(dx_m, [-0.95, -0.48, 0.0, 0.48, 0.95])

        # ch1: vertical hip height (image Y increases downward -> flip sign)
        dz_m = ((base_hip_y - hip_y) / base_torso) * 0.50
        ch1 = quantize_value(dz_m, [-0.42, -0.18, 0.0, 0.36])

        # ch2: spine roll angle (deg)
        roll_deg = math.degrees(math.atan2(sh_x - hip_x, max(1e-4, hip_y - sh_y)))
        ch2 = quantize_value(roll_deg, [-26.0, 0.0, 26.0])

        # ch3: chest yaw (depth difference between left and right shoulder z)
        yaw_deg = float(np.clip((l_sh.z - r_sh.z) * 140.0, -45.0, 45.0))
        ch3 = quantize_value(yaw_deg, [-34.0, 0.0, 34.0])

        # ch4 / ch5: left & right arm elevation (0 down, 1 horizontal, 2 raised, 3 tucked)
        def arm_state(sh, wr):
            dy = sh.y - wr.y  # positive = wrist above shoulder
            dx = abs(wr.x - sh.x)
            if dx < 0.08 and abs(dy) < 0.10:
                return 3
            if dy > 0.12:
                return 2
            if dy < -0.12:
                return 0
            return 1

        ch4 = arm_state(l_sh, l_wr)
        ch5 = arm_state(r_sh, r_wr)
        seq.append([ch0, ch1, ch2, ch3, ch4, ch5])

    return seq


def main():
    parser = argparse.ArgumentParser(description="Extract 6-channel dance reference from video")
    parser.add_argument("--video", required=True)
    parser.add_argument("--name", default="custom_dance")
    parser.add_argument("--beat-dt", type=float, default=0.18)
    parser.add_argument("--max-beats", type=int, default=20)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    seq = extract_from_video(Path(args.video), beat_dt=args.beat_dt, max_beats=args.max_beats)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"name": args.name, "beat_dt": args.beat_dt, "sequence": seq}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Extracted {len(seq)} beats -> {out}")


if __name__ == "__main__":
    main()
