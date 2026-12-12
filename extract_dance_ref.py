"""Offline Video-to-6-Channel Reference & Synced Audio Extractor (MediaPipe Pose).

Supports a combined MP4 containing BOTH '闪身步' and '狗熊哆嗦毛' via --start-sec / --end-sec!
Features:
  1. Extracts quantized 6-channel motion reference sequence using MediaPipe Pose.
  2. Preserves horizontal hip travel (crucial for '闪身步') and shoulder yaw (crucial for '狗熊哆嗦毛').
  3. Extracts the exact synced audio clip (.wav) via ffmpeg so UE5 Sequencer / BGM stays beat-locked.
  4. Renders a side-by-side comparison GIF (Original Video Frame vs Extracted 6-Channel Skeleton)
     so you can visually verify accuracy before RL training.
  5. Optionally writes directly into `wall_config.json` (--update-config).

Example (extracting both segments from a combined video):
  python extract_dance_ref.py --video "《闪身步》《狗熊哆嗦毛》原版视频.mp4" \
      --name shanshenbu --start-sec 2.0 --end-sec 6.0 --beat-dt 0.16 \
      --preview-gif outputs/refs/shanshenbu_compare.gif --update-config

  python extract_dance_ref.py --video "《闪身步》《狗熊哆嗦毛》原版视频.mp4" \
      --name gouxiong_duosuomao --start-sec 8.5 --end-sec 14.0 --beat-dt 0.14 \
      --preview-gif outputs/refs/gouxiong_compare.gif --update-config
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


def quantize_value(val: float, bins: List[float]) -> int:
    diffs = [abs(val - b) for b in bins]
    return int(np.argmin(diffs))


def extract_audio_segment(video_path: Path, start_sec: float, end_sec: Optional[float], out_wav: Path) -> Optional[Path]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("[Warn] ffmpeg not found; skipping synced audio extraction.")
        return None
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-ss", str(start_sec)]
    if end_sec is not None and end_sec > start_sec:
        cmd += ["-t", str(round(end_sec - start_sec, 3))]
    cmd += ["-i", str(video_path), "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(out_wav)]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_wav if res.returncode == 0 and out_wav.exists() else None


def extract_from_video(
    video_path: Path,
    beat_dt: float,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    max_beats: int = 48,
) -> Tuple[List[List[int]], List[np.ndarray], float]:
    import cv2  # type: ignore
    import mediapipe as mp  # type: ignore

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_frame = int(round(start_sec * fps))
    end_frame = int(round(end_sec * fps)) if (end_sec is not None and end_sec > start_sec) else int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 10**9)
    frame_stride = max(1, int(round(fps * beat_dt)))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1)
    raw_lms = []
    preview_rgbs: List[np.ndarray] = []

    cur = start_frame
    while cap.isOpened() and cur <= end_frame and len(raw_lms) < max_beats:
        ok, frame = cap.read()
        if not ok:
            break
        if (cur - start_frame) % frame_stride == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res.pose_landmarks:
                raw_lms.append(res.pose_landmarks.landmark)
                preview_rgbs.append(rgb)
        cur += 1
    cap.release()
    pose.close()

    if not raw_lms:
        raise RuntimeError(f"No human pose detected between {start_sec}s and {end_sec}s in {video_path}.")

    # Normalize against median standing baseline across clip so side-steps stay centered
    hip_xs = [0.5 * (lm[23].x + lm[24].x) for lm in raw_lms]
    hip_ys = [0.5 * (lm[23].y + lm[24].y) for lm in raw_lms]
    torsos = [max(0.06, abs(0.5 * (lm[23].y + lm[24].y) - 0.5 * (lm[11].y + lm[12].y))) for lm in raw_lms]
    base_hip_x = float(np.median(hip_xs))
    base_hip_y = float(np.percentile(hip_ys, 45))
    base_torso = float(np.median(torsos))

    seq: List[List[int]] = []
    for lm in raw_lms:
        l_sh, r_sh = lm[11], lm[12]
        l_wr, r_wr = lm[15], lm[16]
        l_hip, r_hip = lm[23], lm[24]

        hip_x = 0.5 * (l_hip.x + r_hip.x)
        hip_y = 0.5 * (l_hip.y + r_hip.y)
        sh_x = 0.5 * (l_sh.x + r_sh.x)
        sh_y = 0.5 * (l_sh.y + r_sh.y)

        # ch0: horizontal hip shift (meters equivalent)
        dx_m = ((hip_x - base_hip_x) / base_torso) * 0.70
        ch0 = quantize_value(dx_m, [-0.95, -0.48, 0.0, 0.48, 0.95])

        # ch1: vertical hip bounce / crouch / jump (image Y goes down)
        dz_m = ((base_hip_y - hip_y) / base_torso) * 0.65
        ch1 = quantize_value(dz_m, [-0.42, -0.18, 0.0, 0.36])

        # ch2: spine roll angle
        roll_deg = math.degrees(math.atan2(sh_x - hip_x, max(1e-4, hip_y - sh_y)))
        ch2 = quantize_value(roll_deg, [-26.0, 0.0, 26.0])

        # ch3: chest yaw twist (key feature for '狗熊哆嗦毛')
        yaw_deg = float(np.clip((l_sh.z - r_sh.z) * 165.0, -45.0, 45.0))
        ch3 = quantize_value(yaw_deg, [-34.0, 0.0, 34.0])

        # ch4 / ch5: arms (viewer-left vs viewer-right)
        def arm_state(sh, wr):
            dy = sh.y - wr.y
            dx = abs(wr.x - sh.x)
            if dx < 0.085 and abs(dy) < 0.11:
                return 3  # tucked / martial frame
            if dy > 0.10:
                return 2  # raised high
            if dy < -0.12:
                return 0  # down
            return 1      # horizontal

        ch4 = arm_state(l_sh, l_wr)
        ch5 = arm_state(r_sh, r_wr)
        seq.append([ch0, ch1, ch2, ch3, ch4, ch5])

    actual_dt = frame_stride / fps
    return seq, preview_rgbs, round(actual_dt, 4)


def render_side_by_side_preview(
    seq: List[List[int]],
    preview_rgbs: List[np.ndarray],
    beat_dt: float,
    out_gif: Path,
    title: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    from visualize_wall import _draw_character
    from wall_env import WallChallengeEnv

    env = WallChallengeEnv(character="deepseek_child")
    fig, (ax_vid, ax_sim) = plt.subplots(1, 2, figsize=(10.5, 4.8), facecolor="#0f172a")

    def draw(i: int):
        ax_vid.clear()
        ax_vid.imshow(preview_rgbs[i])
        ax_vid.axis("off")
        ax_vid.set_title(f"Original Video | Beat {i + 1}/{len(seq)} (t={i * beat_dt:.2f}s)", color="#f8fafc", fontsize=10)

        ax_sim.clear()
        ax_sim.set_facecolor("#111827")
        ax_sim.set_xlim(-env.stage_w / 2.0, env.stage_w / 2.0)
        ax_sim.set_ylim(-0.1, env.stage_h)
        ax_sim.set_aspect("equal")
        ax_sim.axhline(0.0, color="#38bdf8", lw=2.0)
        _draw_character(ax_sim, env, seq[i], color="#3b82f6", accent="#1e3a8a")
        ax_sim.set_title(f"{title} | 6-Ch Code: {''.join(str(x) for x in seq[i])}", color="#f8fafc", fontsize=10)
        ax_sim.tick_params(colors="#94a3b8", labelsize=8)

    fps = max(3, min(15, int(round(1.0 / max(0.06, beat_dt)))))
    anim = FuncAnimation(fig, draw, frames=len(seq), interval=int(beat_dt * 1000))
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_gif), writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Extract 6-channel dance reference + synced audio from MP4 video")
    parser.add_argument("--video", required=True, help="Path to source MP4 video")
    parser.add_argument("--name", required=True, help="Dance key, e.g. shanshenbu or gouxiong_duosuomao")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Clip start time in seconds")
    parser.add_argument("--end-sec", type=float, default=None, help="Clip end time in seconds")
    parser.add_argument("--beat-dt", type=float, default=0.15, help="Seconds per beat sample")
    parser.add_argument("--max-beats", type=int, default=48)
    parser.add_argument("--out", default="", help="Output reference JSON path")
    parser.add_argument("--preview-gif", default="", help="Optional side-by-side verification GIF path")
    parser.add_argument("--extract-audio", action="store_true", help="Extract synced WAV audio segment via ffmpeg")
    parser.add_argument("--update-config", action="store_true", help="Write extracted sequence straight into wall_config.json")
    args = parser.parse_args()

    vid = Path(args.video)
    seq, rgbs, actual_dt = extract_from_video(
        vid, beat_dt=args.beat_dt, start_sec=args.start_sec, end_sec=args.end_sec, max_beats=args.max_beats
    )

    audio_rel = ""
    if args.extract_audio:
        wav_path = Path(__file__).parent / "outputs" / "audio" / f"{args.name}_synced.wav"
        res_wav = extract_audio_segment(vid, args.start_sec, args.end_sec, wav_path)
        if res_wav:
            audio_rel = str(res_wav)
            print(f"Extracted synced audio -> {res_wav}")

    out_path = Path(args.out) if args.out else (Path(__file__).parent / "outputs" / "refs" / f"{args.name}_ref.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": args.name,
        "source_video": vid.name,
        "start_sec": args.start_sec,
        "end_sec": args.end_sec,
        "beat_dt": actual_dt,
        "synced_audio": audio_rel,
        "cues": [f"{args.name} #{i + 1}" for i in range(len(seq))],
        "sequence": seq,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Extracted {len(seq)} beats (dt={actual_dt}s, total={len(seq)*actual_dt:.2f}s) -> {out_path}")

    if args.preview_gif:
        gif_p = Path(args.preview_gif)
        render_side_by_side_preview(seq, rgbs, actual_dt, gif_p, title=args.name)
        print(f"Saved side-by-side comparison GIF -> {gif_p}")

    if args.update_config:
        cfg_path = Path(__file__).parent / "wall_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        entry = cfg["dance_references"].get(args.name, {})
        entry["title"] = f"{args.name} (Extracted from {vid.name} · {len(seq)} beats)"
        entry["beat_dt"] = actual_dt
        entry["synced_audio"] = audio_rel
        entry["cues"] = payload["cues"]
        entry["sequence"] = seq
        cfg["dance_references"][args.name] = entry
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Updated wall_config.json -> dance_references['{args.name}']")


if __name__ == "__main__":
    main()
