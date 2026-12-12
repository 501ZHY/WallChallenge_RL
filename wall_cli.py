"""Zero-API Agent Participation CLI (for Antigravity, Codex, Claude Code, Gemini CLI).

Lets ANY external LLM agent play Hole-in-the-Wall fairly WITHOUT paying for API keys!

Workflow inside Antigravity or Codex:
  1. Start Act 1 challenge (2 walls: Easy Crouch Wall + Complex Pose Wall):
     python wall_cli.py --start --agent gpt_adult_codex --character gpt_adult

  2. Observe current wall (outputs structured JSON prompt + wall cutout PNG image):
     python wall_cli.py --observe --agent gpt_adult_codex

  3. Submit chosen 6-channel pose (either 6-digit code or JSON dict):
     python wall_cli.py --submit 201100 --agent gpt_adult_codex
     # or: python wall_cli.py --submit '{"pelvis_x":3,"pelvis_z":1,"spine_roll":0,"chest_yaw":1,"left_arm":2,"right_arm":1}' --agent gpt_adult_codex

  When all walls finish, automatically exports a UE5 playback JSON + 2D verification GIF!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from visualize_wall import render_episode_gif, render_wall_observation
from wall_env import CHANNEL_KEYS, CHANNEL_SIZES, WallChallengeEnv


SESSIONS_DIR = Path(__file__).parent / "outputs" / "cli_sessions"


def _session_path(agent: str) -> Path:
    safe = agent.replace("/", "_").replace(" ", "_")
    return SESSIONS_DIR / f"{safe}_session.json"


def _parse_action(raw: str) -> List[int]:
    s = raw.strip()
    if s.startswith("{"):
        d = json.loads(s)
        return [int(d[k]) for k in CHANNEL_KEYS]
    if s.startswith("["):
        arr = json.loads(s)
        if len(arr) != 6:
            raise ValueError("Action list must have 6 integers.")
        return [int(x) for x in arr]
    digits = [ch for ch in s if ch.isdigit()]
    if len(digits) != 6:
        raise ValueError(f"Expected 6-digit pose code (e.g. '201100') or JSON dict, got: {raw}")
    return [max(0, min(CHANNEL_SIZES[i] - 1, int(digits[i]))) for i in range(6)]


def cmd_start(args):
    env = WallChallengeEnv(character=args.character)
    walls = args.walls.split(",")
    session = {
        "agent": args.agent,
        "character": args.character,
        "walls": walls,
        "cursor": 0,
        "records": [],
    }
    sp = _session_path(args.agent)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Started Wall Challenge session for '{args.agent}' ({args.character}) with walls: {walls}")
    cmd_observe(args)


def cmd_observe(args):
    sp = _session_path(args.agent)
    if not sp.exists():
        raise FileNotFoundError(f"No active session for '{args.agent}'. Run with --start first.")
    session = json.loads(sp.read_text(encoding="utf-8"))
    idx = int(session["cursor"])
    walls = session["walls"]
    if idx >= len(walls):
        print(f"Session '{args.agent}' is already COMPLETE! ({len(walls)}/{len(walls)} walls finished.)")
        return

    env = WallChallengeEnv(character=session["character"])
    wall_key = walls[idx]
    wall = env.sample_random_wall(int(wall_key.split(":")[1])) if wall_key.startswith("seed:") else env.build_preset_wall(wall_key)

    obs_img = SESSIONS_DIR / f"{args.agent}_wall{idx + 1}_{wall.wall_id}_obs.png"
    render_wall_observation(env, wall, obs_img)

    print("\n================ CURRENT WALL OBSERVATION ================")
    print(f"Wall {idx + 1}/{len(walls)} | ID: {wall.wall_id}")
    print(f"Visual Preview Image (open/view this!): {obs_img}")
    print("----------------------------------------------------------")
    print(env.format_wall_prompt(wall))
    print("==========================================================")
    print(f"Submit your 6-digit pose with:\n  python wall_cli.py --submit <6_DIGITS> --agent {args.agent}")


def cmd_submit(args):
    sp = _session_path(args.agent)
    if not sp.exists():
        raise FileNotFoundError(f"No active session for '{args.agent}'. Run with --start first.")
    session = json.loads(sp.read_text(encoding="utf-8"))
    idx = int(session["cursor"])
    walls = session["walls"]
    if idx >= len(walls):
        print("All walls already completed.")
        return

    action = _parse_action(args.submit)
    env = WallChallengeEnv(character=session["character"])
    wall_key = walls[idx]
    wall = env.sample_random_wall(int(wall_key.split(":")[1])) if wall_key.startswith("seed:") else env.build_preset_wall(wall_key)
    res = env.verify_wall_pose(wall, action)

    rec = {
        "wall_index": idx + 1,
        "wall_id": wall.wall_id,
        "wall_title": wall.title,
        "thought": args.thought or "",
        **res,
    }
    session["records"].append(rec)
    session["cursor"] = idx + 1
    sp.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n[RESULT] Wall {idx + 1}/{len(walls)} ({wall.wall_id}) -> {res['event']} | "
        f"action={''.join(str(x) for x in action)} | IoU={res['silhouette_iou']:.2f} | "
        f"collision={res['collision_ratio']*100:.1f}% | reward={res['reward']:+.2f}"
    )

    if session["cursor"] >= len(walls):
        # Export UE5 JSON & combined GIF
        ue5_path = SESSIONS_DIR / f"{args.agent}_ue5_trajectory.json"
        env.export_ue5_sequence(args.agent, "cli_wall_run", session["records"], ue5_path)

        gif_frames = []
        for r in session["records"]:
            w_id = r["wall_id"]
            w_obj = env.sample_random_wall(int(w_id.split("_")[-1])) if w_id.startswith("rand_seed_") else env.build_preset_wall(w_id)
            for _ in range(4):
                gif_frames.append(
                    {
                        "action": r["action"],
                        "wall_mask": w_obj.cutout_mask,
                        "wall_alpha": 0.85,
                        "event": r["event"],
                        "reward": r["reward"],
                        "banner": f"Wall {r['wall_index']}: {r['event']} (IoU={r['silhouette_iou']:.2f})",
                    }
                )
        gif_path = SESSIONS_DIR / f"{args.agent}_result.gif"
        png_path = SESSIONS_DIR / f"{args.agent}_result.png"
        render_episode_gif(env, gif_frames, gif_path, png_path, title=f"{args.agent} ({session['character']})")
        passed_cnt = sum(1 for r in session["records"] if r["passed"])
        print(f"\n=== CHALLENGE FINISHED: {passed_cnt}/{len(walls)} PASSED ===")
        print(f"UE5 Trajectory JSON: {ue5_path}")
        print(f"2D Replay GIF:       {gif_path}")
    else:
        cmd_observe(args)


def main():
    parser = argparse.ArgumentParser(description="Zero-API Wall Challenge CLI for Antigravity / Codex")
    parser.add_argument("--agent", default="gpt_adult_agent", help="Participant name")
    parser.add_argument("--character", choices=["gpt_adult", "deepseek_child"], default="gpt_adult")
    parser.add_argument("--walls", default="act1_wall1_crouch,act1_wall2_complex_pose", help="Comma-separated wall keys or seed:<int>")
    parser.add_argument("--start", action="store_true", help="Initialize a new challenge session")
    parser.add_argument("--observe", action="store_true", help="Print current wall prompt and generate visual PNG")
    parser.add_argument("--submit", default="", help="Submit 6-digit pose code (e.g. 201100) or JSON dict")
    parser.add_argument("--thought", default="", help="Optional short reasoning caption for video overlay")
    args = parser.parse_args()

    if args.start:
        cmd_start(args)
    elif args.submit:
        cmd_submit(args)
    elif args.observe:
        cmd_observe(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
