"""2D Stage Visualizer for Hole-in-the-Wall + Flash Side-Step + Bear Shake.

Produces:
1. Clean Wall Observation PNG (for Antigravity / Codex zero-API agents to view).
2. Animated 2D Stage + 6-Channel Virtual Gamepad GIF & Snapshot PNG (showing
   character skeleton + stylized skirt/hair sway, foam wall cutout, PASS vs
   RAGDOLL_SPLASH pool drop, and Dance Wall-Reveal transition).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from wall_env import CHANNEL_KEYS, CHANNEL_SIZES, WallChallengeEnv, WallSpec


def _draw_character(
    ax,
    env: WallChallengeEnv,
    action: Sequence[int],
    color: str,
    accent: str,
    fallen: bool = False,
    splash_progress: float = 0.0,
):
    joints = env.forward_kinematics(action)
    sc = float(env.char_cfg["scale"])

    # If knocked into water pool, apply dramatic tilt & drop offset
    offset = np.array([0.0, 0.0])
    rot_ang = 0.0
    if fallen:
        rot_ang = math.radians(55.0 * min(1.0, splash_progress))
        offset = np.array([0.25 * splash_progress, -0.55 * splash_progress])

    def xf(pt: np.ndarray) -> np.ndarray:
        if not fallen:
            return pt
        c, s = math.cos(rot_ang), math.sin(rot_ang)
        rel = pt - joints["pelvis"]
        r = np.array([rel[0] * c - rel[1] * s, rel[0] * s + rel[1] * c])
        return joints["pelvis"] + r + offset

    j = {k: xf(v) for k, v in joints.items()}
    vals = env.decode_action_values(action)
    yaw_sway = vals["chest_yaw_deg"] / 34.0 * 0.14 * sc

    # Stylized flowing long hair behind head/torso (sways with chest_yaw)
    head = j["head"]
    hair_poly = np.array(
        [
            head + np.array([-0.19 * sc, 0.08 * sc]),
            head + np.array([0.19 * sc, 0.08 * sc]),
            j["pelvis"] + np.array([0.24 * sc + yaw_sway, -0.05 * sc]),
            j["pelvis"] + np.array([-0.24 * sc + yaw_sway, -0.05 * sc]),
        ]
    )
    ax.add_patch(patches.Polygon(hair_poly, closed=True, facecolor=accent, alpha=0.45, edgecolor="none", zorder=3))

    # Stylized flared skirt polygon (sways opposite to movement)
    pelvis = j["pelvis"]
    l_knee, r_knee = j["l_knee"], j["r_knee"]
    skirt_w = 0.34 * sc if env.character_key == "deepseek_child" else 0.38 * sc
    skirt_drop = 0.36 * sc if env.character_key == "deepseek_child" else 0.62 * sc
    skirt_poly = np.array(
        [
            pelvis + np.array([-0.14 * sc, 0.05 * sc]),
            pelvis + np.array([0.14 * sc, 0.05 * sc]),
            pelvis + np.array([skirt_w + yaw_sway * 0.8, -skirt_drop]),
            pelvis + np.array([-skirt_w + yaw_sway * 0.8, -skirt_drop]),
        ]
    )
    ax.add_patch(patches.Polygon(skirt_poly, closed=True, facecolor=color, alpha=0.55, edgecolor="#ffffff", lw=1.2, zorder=4))

    # Optional wings / tail silhouette markers
    if env.char_cfg.get("has_wings"):
        ch = j["chest"]
        for side_s in (-1.0, 1.0):
            wing = np.array(
                [
                    ch + np.array([side_s * 0.12 * sc, 0.02 * sc]),
                    ch + np.array([side_s * 0.52 * sc, 0.14 * sc]),
                    ch + np.array([side_s * 0.44 * sc, -0.22 * sc]),
                ]
            )
            ax.add_patch(patches.Polygon(wing, closed=True, facecolor="#f8fafc", alpha=0.5, edgecolor=accent, lw=1.0, zorder=2))

    # Skeleton limbs
    limb_pairs = [
        ("pelvis", "chest", 6.5),
        ("l_shoulder", "r_shoulder", 5.0),
        ("l_shoulder", "l_elbow", 4.0),
        ("l_elbow", "l_hand", 3.5),
        ("r_shoulder", "r_elbow", 4.0),
        ("r_elbow", "r_hand", 3.5),
        ("pelvis", "l_knee", 4.5),
        ("l_knee", "l_foot", 4.0),
        ("pelvis", "r_knee", 4.5),
        ("r_knee", "r_foot", 4.0),
    ]
    for a_k, b_k, lw in limb_pairs:
        ax.plot([j[a_k][0], j[b_k][0]], [j[a_k][1], j[b_k][1]], color="#ffffff", lw=lw, solid_capstyle="round", zorder=6)
        ax.plot([j[a_k][0], j[b_k][0]], [j[a_k][1], j[b_k][1]], color=color, lw=max(1.5, lw - 2.0), solid_capstyle="round", zorder=7)

    # Head
    ax.add_patch(patches.Circle(head, 0.14 * sc, facecolor=color, edgecolor="#ffffff", lw=1.8, zorder=8))

    # Splash droplets when fallen
    if fallen and splash_progress > 0.2:
        sx = np.linspace(pelvis[0] - 0.6, pelvis[0] + 0.6, 9)
        sz = np.abs(np.sin(np.linspace(0, math.pi, 9))) * 0.45 * splash_progress
        ax.scatter(sx, sz, color="#38bdf8", s=45, alpha=0.85, zorder=9)


def render_wall_observation(env: WallChallengeEnv, wall: WallSpec, out_path: str | Path) -> Path:
    """Render clean wall-only observation PNG for Antigravity / Codex to inspect visually."""
    fig, ax = plt.subplots(figsize=(7.2, 4.8), facecolor="#0f172a")
    ax.set_facecolor("#0b1220")

    # Show solid foam wall (purple-slate) vs transparent dark cutout hole
    wall_img = np.zeros((env.grid_h, env.grid_w, 4), dtype=np.float32)
    solid = ~wall.cutout_mask
    wall_img[solid] = [0.35, 0.28, 0.62, 0.92]
    wall_img[~solid] = [0.05, 0.10, 0.18, 0.25]

    ax.imshow(
        wall_img,
        origin="lower",
        extent=[-env.stage_w / 2.0, env.stage_w / 2.0, 0.0, env.stage_h],
        aspect="equal",
        zorder=2,
    )

    # Subtle neutral standing reference silhouette (ghost) so visual agent can judge scale!
    _draw_character(ax, env, [2, 2, 1, 1, 0, 0], color="#64748b", accent="#475569")

    # Draw coordinate grid + pool floor
    ax.axhline(0.0, color="#38bdf8", lw=3.0)
    ax.grid(color="#334155", ls="--", lw=0.6, alpha=0.6)
    ax.set_xlim(-env.stage_w / 2.0, env.stage_w / 2.0)
    ax.set_ylim(-0.15, env.stage_h)
    ax.set_xlabel("X (meters)  [0:-0.95 | 1:-0.48 | 2:0.0 | 3:+0.48 | 4:+0.95]", color="#cbd5e1", fontsize=9)
    ax.set_ylabel("Height Z (meters)", color="#cbd5e1", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.set_title(
        f"WALL OBSERVATION | {env.character_key} (H={env.char_cfg['height_m']}m) | {wall.wall_id}",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold",
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def render_episode_gif(
    env: WallChallengeEnv,
    frames: List[Dict[str, Any]],
    gif_path: str | Path,
    png_path: Optional[str | Path] = None,
    title: str = "Wall Challenge",
    fps: int = 8,
) -> None:
    """Render an animated sequence of wall trials and/or viral dance beats with 6-channel HUD."""
    fig = plt.figure(figsize=(11.2, 5.8), facecolor="#0f172a")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.14)
    ax_stage = fig.add_subplot(gs[0, 0])
    ax_hud = fig.add_subplot(gs[0, 1])

    def draw(idx: int):
        fr = frames[idx]
        ax_stage.clear()
        ax_stage.set_facecolor("#111827")
        ax_stage.set_xlim(-env.stage_w / 2.0, env.stage_w / 2.0)
        ax_stage.set_ylim(-0.35, env.stage_h + 0.05)
        ax_stage.set_aspect("equal")
        ax_stage.tick_params(colors="#94a3b8", labelsize=8)

        # Water pool below stage
        pool = patches.Rectangle((-env.stage_w / 2.0, -0.35), env.stage_w, 0.35, facecolor="#0284c7", alpha=0.65, zorder=1)
        ax_stage.add_patch(pool)
        ax_stage.axhline(0.0, color="#e2e8f0", lw=2.4, zorder=2)

        # Draw foam wall if present and not hidden (wall-reveal gag!)
        wall_mask = fr.get("wall_mask")
        wall_alpha = float(fr.get("wall_alpha", 0.85))
        if wall_mask is not None and wall_alpha > 0.01:
            wall_img = np.zeros((env.grid_h, env.grid_w, 4), dtype=np.float32)
            solid = ~wall_mask
            event = fr.get("event", "")
            if event == "RAGDOLL_SPLASH":
                wall_img[solid] = [0.78, 0.18, 0.24, wall_alpha]
            elif event == "PASS_WALL":
                wall_img[solid] = [0.10, 0.58, 0.42, wall_alpha * 0.75]
            else:
                wall_img[solid] = [0.36, 0.26, 0.65, wall_alpha]
            ax_stage.imshow(
                wall_img,
                origin="lower",
                extent=[-env.stage_w / 2.0, env.stage_w / 2.0, 0.0, env.stage_h],
                aspect="equal",
                zorder=5,
            )

        # Draw character
        event = fr.get("event", "")
        fallen = event == "RAGDOLL_SPLASH"
        splash_p = float(fr.get("splash_progress", 0.8 if fallen else 0.0))
        _draw_character(
            ax_stage,
            env,
            fr["action"],
            color=env.char_cfg["primary_color"],
            accent=env.char_cfg["accent_color"],
            fallen=fallen,
            splash_progress=splash_p,
        )

        banner = fr.get("banner", "")
        ax_stage.set_title(f"{title}\n{banner}", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=6)

        # ---------- Right: 6-Channel Virtual Controller HUD ----------
        ax_hud.clear()
        ax_hud.set_facecolor("#1e293b")
        ax_hud.set_xlim(0, 1)
        ax_hud.set_ylim(0, 1)
        ax_hud.axis("off")
        ax_hud.set_title("6-Channel Control Rig Gamepad", color="#f8fafc", fontsize=10.5, fontweight="bold")

        act = fr["action"]
        labels = ["CH0 Pelvis X", "CH1 Crouch/Jump", "CH2 Spine Roll", "CH3 Chest Yaw", "CH4 Left Arm", "CH5 Right Arm"]
        for ch_i, (k, lbl) in enumerate(zip(CHANNEL_KEYS, labels)):
            y0 = 0.86 - ch_i * 0.115
            n_opt = CHANNEL_SIZES[ch_i]
            chosen = int(act[ch_i])
            ax_hud.text(0.05, y0 + 0.035, f"{lbl}: {chosen}", color="#e2e8f0", fontsize=8.8, family="monospace")
            # Draw segmented channel buttons
            bw = 0.86 / n_opt
            for opt in range(n_opt):
                is_sel = opt == chosen
                rect = patches.FancyBboxPatch(
                    (0.05 + opt * bw + 0.008, y0 - 0.028),
                    bw - 0.016,
                    0.048,
                    boxstyle="round,pad=0.006",
                    facecolor="#38bdf8" if is_sel else "#0f172a",
                    edgecolor="#38bdf8" if is_sel else "#475569",
                    lw=1.3,
                )
                ax_hud.add_patch(rect)
                ax_hud.text(
                    0.05 + (opt + 0.5) * bw,
                    y0 - 0.004,
                    str(opt),
                    color="#0f172a" if is_sel else "#94a3b8",
                    fontsize=8.5,
                    ha="center",
                    va="center",
                    fontweight="bold",
                )

        ev_col = "#ef4444" if fallen else ("#10b981" if event in ("PASS_WALL", "DANCE_REVEAL") else "#facc15")
        rew = fr.get("reward", 0.0)
        ax_hud.text(0.05, 0.13, f"Action Code: {''.join(str(x) for x in act)}  |  Reward: {rew:+.2f}", color="#f8fafc", fontsize=9.2, family="monospace")
        ax_hud.text(0.05, 0.05, f"Event: {event or 'ACTIVE'}", color=ev_col, fontsize=10.5, fontweight="bold", family="monospace")

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=1000 // fps)
    Path(gif_path).parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(gif_path), writer=PillowWriter(fps=fps))
    if png_path is not None:
        draw(len(frames) - 1)
        Path(png_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(png_path), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
