"""Three-Act Showdown Demo & UE5 Trajectory Exporter.

Rehearses the exact 3-Act video script in 2D and exports UE5 Control Rig JSONs:
  Act 1: Model B (GPT Adult) smoothly clears Wall 1 (Crouch) & Wall 2 (Complex Pose).
  Act 2: Untrained DeepSeek Child tries Wall 1 -> smacked into water pool (RAGDOLL_SPLASH).
  Act 3: RLVR-Trained DeepSeek Child clears Wall 1 & Wall 2, then performs
         '闪身步' (Flash Side-Step) + '狗熊哆嗦毛' (Bear Shake)!

Usage:
  # Local Mac / CPU storyboard & verifier preview:
  python run_three_acts_demo.py

  # RTX 5070 Ti with real trained DeepSeek-1.5B GRPO LoRA:
  python run_three_acts_demo.py --rl-lora outputs/wall_grpo_5070ti/ckpt_final
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

from visualize_wall import render_episode_gif
from wall_env import WallChallengeEnv


def main():
    parser = argparse.ArgumentParser(description="Run 3-Act Wall Challenge Storyboard & Export UE5 JSONs")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    parser.add_argument("--rl-lora", default="", help="Optional path/HF repo to trained 6-channel LoRA")
    parser.add_argument("--out-dir", default="outputs/three_acts")
    args = parser.parse_args()

    out_dir = Path(__file__).parent / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional real LoRA policy on 5070 Ti
    rl_policy = None
    if args.rl_lora:
        import torch  # type: ignore
        from peft import PeftModel  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        from train_wall_grpo import SixChannelLoRAPolicy

        print(f"Loading trained RLVR LoRA from {args.rl_lora} ...")
        rl_policy = SixChannelLoRAPolicy(model_id=args.model, load_in_4bit=False)
        rl_policy.model = PeftModel.from_pretrained(rl_policy.model.base_model.model, args.rl_lora)
        rl_policy.model.eval()

    # =========================================================================
    # ACT 1: Model B (GPT Adult) smoothly clears Wall 1 & Wall 2
    # =========================================================================
    env_gpt = WallChallengeEnv(character="gpt_adult")
    w1_gpt = env_gpt.build_preset_wall("act1_wall1_crouch")
    w2_gpt = env_gpt.build_preset_wall("act1_wall2_complex_pose")

    act1_actions = [(w1_gpt, [2, 0, 1, 1, 0, 0]), (w2_gpt, [3, 1, 0, 1, 2, 1])]
    act1_ue5: List[Dict[str, Any]] = []
    act1_frames: List[Dict[str, Any]] = []
    for idx, (wall, pose) in enumerate(act1_actions, 1):
        res = env_gpt.verify_wall_pose(wall, pose)
        act1_ue5.append({"wall_id": wall.wall_id, **res})
        print(f"[ACT 1 | GPT Adult] Wall {idx} ({wall.wall_id}) -> {res['event']} | IoU={res['silhouette_iou']:.2f} | rw={res['reward']:+.2f}")
        for _ in range(5):
            act1_frames.append(
                {
                    "action": pose,
                    "wall_mask": wall.cutout_mask,
                    "wall_alpha": 0.82,
                    "event": res["event"],
                    "reward": res["reward"],
                    "banner": f"ACT 1: GPT Adult - Wall {idx} ({res['event']})",
                }
            )
    env_gpt.export_ue5_sequence("gpt_adult", "act1_gpt_clear_two_walls", act1_ue5, out_dir / "act1_gpt_adult_ue5.json")
    render_episode_gif(env_gpt, act1_frames, out_dir / "act1_gpt_adult.gif", out_dir / "act1_gpt_adult.png", title="ACT 1: GPT Adult (Model B)", fps=5)

    # =========================================================================
    # ACT 2: Untrained DeepSeek Child tries Wall 1 -> SMACKED into water pool!
    # =========================================================================
    env_ds = WallChallengeEnv(character="deepseek_child")
    w1_ds = env_ds.build_preset_wall("act1_wall1_crouch")
    # Untrained naive guess: stands upright raising arms -> hits low beam!
    bad_pose = [2, 2, 1, 1, 2, 2]
    res_fail = env_ds.verify_wall_pose(w1_ds, bad_pose)
    print(f"[ACT 2 | DeepSeek Untrained] Wall 1 -> {res_fail['event']} | collision={res_fail['collision_ratio']*100:.1f}% | rw={res_fail['reward']:+.2f}")
    act2_frames = []
    for step_i in range(6):
        act2_frames.append(
            {
                "action": bad_pose,
                "wall_mask": w1_ds.cutout_mask,
                "wall_alpha": 0.88,
                "event": "WALL_APPROACH" if step_i < 2 else res_fail["event"],
                "splash_progress": max(0.0, (step_i - 1) / 4.0),
                "reward": res_fail["reward"],
                "banner": "ACT 2: Untrained DeepSeek -> SMACKED INTO POOL!" if step_i >= 2 else "ACT 2: Untrained DeepSeek approaching Wall 1...",
            }
        )
    env_ds.export_ue5_sequence("deepseek_child_untrained", "act2_deepseek_splash", [{"wall_id": w1_ds.wall_id, **res_fail}], out_dir / "act2_deepseek_fail_ue5.json")
    render_episode_gif(env_ds, act2_frames, out_dir / "act2_deepseek_fail.gif", out_dir / "act2_deepseek_fail.png", title="ACT 2: Untrained DeepSeek (Splash!)", fps=5)

    # =========================================================================
    # ACT 3: RLVR-Trained DeepSeek clears Wall 1 & 2 + 闪身步 + 狗熊哆嗦毛!
    # =========================================================================
    w2_ds = env_ds.build_preset_wall("act1_wall2_complex_pose")
    act3_ue5: List[Dict[str, Any]] = []
    act3_frames: List[Dict[str, Any]] = []

    for idx, wall in enumerate((w1_ds, w2_ds), 1):
        if rl_policy is not None:
            pose, _, _ = rl_policy.sample_6ch(env_ds.format_wall_prompt(wall), greedy=True)
        else:
            pose = list(wall.target_pose) if wall.target_pose else [2, 0, 1, 1, 0, 0]
        res = env_ds.verify_wall_pose(wall, pose)
        act3_ue5.append({"phase": "wall", "wall_id": wall.wall_id, **res})
        print(f"[ACT 3 | DeepSeek RLVR] Wall {idx} ({wall.wall_id}) -> {res['event']} | IoU={res['silhouette_iou']:.2f} | rw={res['reward']:+.2f}")
        for _ in range(4):
            act3_frames.append(
                {
                    "action": pose,
                    "wall_mask": wall.cutout_mask,
                    "wall_alpha": 0.80,
                    "event": res["event"],
                    "reward": res["reward"],
                    "banner": f"ACT 3: DeepSeek RLVR - Wall {idx} ({res['event']})",
                }
            )

    # Grand Finale: 闪身步 (Flash Side-Step) + 狗熊哆嗦毛 (Bear Shake)
    for dance_key, label in [("shanshenbu", "Flash Side-Step"), ("gouxiong_duosuomao", "Bear Shake")]:
        _, beat_dt, ref_seq = env_ds.get_dance_sequence(dance_key)
        prev_act = [2, 2, 1, 1, 0, 0]
        tot_dance_r = 0.0
        for t, target_pose in enumerate(ref_seq):
            if rl_policy is not None:
                pose, _, _ = rl_policy.sample_6ch(env_ds.format_dance_prompt(dance_key, t, prev_act), greedy=True)
            else:
                pose = target_pose
            dres = env_ds.verify_dance_step(dance_key, t, pose, prev_action=prev_act)
            tot_dance_r += dres["reward"]
            act3_ue5.append({"phase": dance_key, "beat_dt": beat_dt, **dres})
            # First half of beats show faint silhouette walls, then walls vanish for the reveal!
            wall_alpha = 0.38 if t < len(ref_seq) // 2 else 0.0
            act3_frames.append(
                {
                    "action": pose,
                    "wall_mask": env_ds.rasterize_character(target_pose) if wall_alpha > 0 else None,
                    "wall_alpha": wall_alpha,
                    "event": "DANCE_REVEAL" if wall_alpha == 0 else "DANCE_WALL",
                    "reward": dres["reward"],
                    "banner": f"ACT 3 FINALE: {label} (Beat {t + 1}/{len(ref_seq)})",
                }
            )
            prev_act = pose
        print(f"[ACT 3 | DeepSeek RLVR] {label} -> {len(ref_seq)} beats | total_reward={tot_dance_r:+.2f}")

    env_ds.export_ue5_sequence("deepseek_child_rlvr", "act3_deepseek_comeback_and_dance", act3_ue5, out_dir / "act3_deepseek_rlvr_ue5.json")
    render_episode_gif(env_ds, act3_frames, out_dir / "act3_deepseek_rlvr.gif", out_dir / "act3_deepseek_rlvr.png", title="ACT 3: DeepSeek RLVR Comeback + Viral Dances", fps=6)
    print(f"\nAll 3 Acts exported successfully to: {out_dir}")


if __name__ == "__main__":
    main()
