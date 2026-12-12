"""Wall Challenge + Flash Side-Step + Bear Shake 6-Channel Physics & RLVR Verifier.

Shared between:
- Line B (Mac framework + Antigravity/Codex zero-API CLI evaluation)
- Line B (RTX 5070 Ti 6-Channel Multi-Task GRPO training)
- UE5 (Control Rig 6-channel playback + Chaos Cloth / KawaiiPhysics + Ragdoll splash)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


CHANNEL_KEYS = ["pelvis_x", "pelvis_z", "spine_roll", "chest_yaw", "left_arm", "right_arm"]
CHANNEL_SIZES = [5, 4, 3, 3, 4, 4]  # 2,880 unique full-body poses


def load_wall_config(path: Optional[str | Path] = None) -> Dict[str, Any]:
    p = Path(path) if path else Path(__file__).parent / "wall_config.json"
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


@dataclass
class WallSpec:
    wall_id: str
    title: str
    cutout_mask: np.ndarray  # [H, W] bool, True = open hole, False = solid foam wall
    target_pose: Optional[List[int]]
    keypoint_hints: Dict[str, List[float]]
    cutout_bounds: Dict[str, float]


class WallChallengeEnv:
    """Unified 6-channel skeleton environment supporting both Hole-in-the-Wall and Viral Dances."""

    def __init__(self, config_path: Optional[str | Path] = None, character: str = "deepseek_child"):
        self.cfg = load_wall_config(config_path)
        self.stage = self.cfg["stage"]
        self.channels = self.cfg["channels"]
        self.character_key = character
        self.char_cfg = self.cfg["characters"][character]

        self.grid_w = int(self.stage["grid_w"])
        self.grid_h = int(self.stage["grid_h"])
        self.stage_w = float(self.stage["width"])
        self.stage_h = float(self.stage["height"])
        self.xs = np.linspace(-self.stage_w / 2.0, self.stage_w / 2.0, self.grid_w)
        self.zs = np.linspace(0.0, self.stage_h, self.grid_h)
        self.gx, self.gz = np.meshgrid(self.xs, self.zs)

        self.rng = np.random.default_rng(42)

    def set_character(self, character: str) -> None:
        self.character_key = character
        self.char_cfg = self.cfg["characters"][character]

    # ------------------------------------------------------------------
    # 6-Channel Forward Kinematics (matches UE5 Control Rig parameters)
    # ------------------------------------------------------------------
    def decode_action_values(self, action: Sequence[int]) -> Dict[str, float]:
        a = [max(0, min(CHANNEL_SIZES[i] - 1, int(action[i]))) for i in range(6)]
        ch = self.channels
        return {
            "pelvis_x_m": float(ch["pelvis_x"]["values_m"][a[0]]),
            "pelvis_z_offset_m": float(ch["pelvis_z"]["values_m"][a[1]]),
            "spine_roll_deg": float(ch["spine_roll"]["values_deg"][a[2]]),
            "chest_yaw_deg": float(ch["chest_yaw"]["values_deg"][a[3]]),
            "left_arm_deg": float(ch["left_arm"]["values_deg"][a[4]]),
            "left_elbow_deg": float(ch["left_arm"]["elbow_bend_deg"][a[4]]),
            "right_arm_deg": float(ch["right_arm"]["values_deg"][a[5]]),
            "right_elbow_deg": float(ch["right_arm"]["elbow_bend_deg"][a[5]]),
        }

    def forward_kinematics(self, action: Sequence[int], scale_override: Optional[float] = None) -> Dict[str, np.ndarray]:
        """Compute 2D front-projected skeleton joints (in meters) from 6 discrete channels."""
        vals = self.decode_action_values(action)
        sc = float(scale_override if scale_override is not None else self.char_cfg["scale"])

        # Base proportions at scale=1.0 (1.68m tall adult)
        leg_h = 0.86 * sc
        torso_h = 0.50 * sc
        head_r = 0.14 * sc
        shoulder_hw = 0.20 * sc
        upper_arm = 0.28 * sc
        forearm = 0.26 * sc

        px = vals["pelvis_x_m"]
        pz_off = vals["pelvis_z_offset_m"] * sc
        pelvis_z = max(0.32 * sc, leg_h + pz_off)
        jump_lift = max(0.0, pz_off)

        roll = math.radians(vals["spine_roll_deg"])
        yaw = math.radians(vals["chest_yaw_deg"])
        # Foreshorten shoulder width slightly when twisting torso (chest_yaw)
        yaw_cos = max(0.45, math.cos(yaw))
        yaw_shift = 0.06 * sc * math.sin(yaw)

        pelvis = np.array([px, pelvis_z], dtype=np.float64)

        # Up vector along rolled spine (roll>0 leans character to viewer's right/+X)
        up = np.array([math.sin(roll), math.cos(roll)], dtype=np.float64)
        right = np.array([math.cos(roll), -math.sin(roll)], dtype=np.float64)

        chest = pelvis + up * torso_h
        head = chest + up * (head_r * 1.45)

        l_shoulder = chest - right * (shoulder_hw * yaw_cos) + np.array([yaw_shift, 0.0])
        r_shoulder = chest + right * (shoulder_hw * yaw_cos) + np.array([yaw_shift, 0.0])

        # Arms: angle 0 = straight horizontal outward, +62 = raised high, -70 = down
        la_rad = math.radians(vals["left_arm_deg"])
        le_rad = math.radians(vals["left_elbow_deg"])
        ra_rad = math.radians(vals["right_arm_deg"])
        re_rad = math.radians(vals["right_elbow_deg"])

        # Viewer-left arm extends toward -X
        l_dir1 = np.array([-math.cos(la_rad), math.sin(la_rad)])
        l_elbow = l_shoulder + l_dir1 * upper_arm
        l_dir2 = np.array([-math.cos(la_rad + le_rad), math.sin(la_rad + le_rad)])
        l_hand = l_elbow + l_dir2 * forearm

        # Viewer-right arm extends toward +X
        r_dir1 = np.array([math.cos(ra_rad), math.sin(ra_rad)])
        r_elbow = r_shoulder + r_dir1 * upper_arm
        r_dir2 = np.array([math.cos(ra_rad + re_rad), math.sin(ra_rad + re_rad)])
        r_hand = r_elbow + r_dir2 * forearm

        # Legs & feet (feet stay on ground unless jumping; knees bend when crouching)
        stance_hw = (0.16 + 0.12 * max(0.0, -pz_off / (0.42 * sc + 1e-6))) * sc
        l_foot = np.array([px - stance_hw, jump_lift], dtype=np.float64)
        r_foot = np.array([px + stance_hw, jump_lift], dtype=np.float64)
        knee_out = (0.04 + 0.16 * max(0.0, -pz_off / (0.42 * sc + 1e-6))) * sc
        l_knee = 0.5 * (pelvis + l_foot) + np.array([-knee_out, 0.02 * sc])
        r_knee = 0.5 * (pelvis + r_foot) + np.array([knee_out, 0.02 * sc])

        return {
            "pelvis": pelvis,
            "chest": chest,
            "head": head,
            "l_shoulder": l_shoulder,
            "l_elbow": l_elbow,
            "l_hand": l_hand,
            "r_shoulder": r_shoulder,
            "r_elbow": r_elbow,
            "r_hand": r_hand,
            "l_knee": l_knee,
            "l_foot": l_foot,
            "r_knee": r_knee,
            "r_foot": r_foot,
        }

    def _dist_to_segment(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        vx, vz = p1[0] - p0[0], p1[1] - p0[1]
        seg_len2 = vx * vx + vz * vz + 1e-12
        t = ((self.gx - p0[0]) * vx + (self.gz - p0[1]) * vz) / seg_len2
        t = np.clip(t, 0.0, 1.0)
        cx = p0[0] + t * vx
        cz = p0[1] + t * vz
        return np.hypot(self.gx - cx, self.gz - cz)

    def rasterize_character(self, action: Sequence[int], scale_override: Optional[float] = None) -> np.ndarray:
        """Rasterize character body + skirt/hair silhouette onto [H, W] bool mask."""
        joints = self.forward_kinematics(action, scale_override=scale_override)
        sc = float(scale_override if scale_override is not None else self.char_cfg["scale"])
        mask = np.zeros((self.grid_h, self.grid_w), dtype=bool)

        # Head circle
        head = joints["head"]
        mask |= np.hypot(self.gx - head[0], self.gz - head[1]) <= 0.15 * sc

        # Body & limb capsules
        capsules = [
            ("pelvis", "chest", 0.16 * sc),
            ("l_shoulder", "l_elbow", 0.065 * sc),
            ("l_elbow", "l_hand", 0.055 * sc),
            ("r_shoulder", "r_elbow", 0.065 * sc),
            ("r_elbow", "r_hand", 0.055 * sc),
            ("pelvis", "l_knee", 0.085 * sc),
            ("l_knee", "l_foot", 0.07 * sc),
            ("pelvis", "r_knee", 0.085 * sc),
            ("r_knee", "r_foot", 0.07 * sc),
        ]
        for a_k, b_k, rad in capsules:
            mask |= self._dist_to_segment(joints[a_k], joints[b_k]) <= rad

        return mask

    def _dilate_mask(self, mask: np.ndarray, radius: int) -> np.ndarray:
        if radius <= 0:
            return mask.copy()
        out = mask.copy()
        h, w = mask.shape
        for dz in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dz * dz > radius * radius + 1:
                    continue
                src_z0 = max(0, -dz)
                src_z1 = min(h, h - dz)
                src_x0 = max(0, -dx)
                src_x1 = min(w, w - dx)
                out[src_z0 + dz : src_z1 + dz, src_x0 + dx : src_x1 + dx] |= mask[src_z0:src_z1, src_x0:src_x1]
        return out

    # ------------------------------------------------------------------
    # Wall Generation (Preset 3-Act Walls + Random Generalization Walls)
    # ------------------------------------------------------------------
    def _summarize_cutout(self, mask: np.ndarray, target_pose: Optional[List[int]]) -> Tuple[Dict[str, List[float]], Dict[str, float]]:
        zs_idx, xs_idx = np.where(mask)
        if len(xs_idx) == 0:
            bounds = {"x_min": 0.0, "x_max": 0.0, "z_min": 0.0, "z_max": 0.0}
        else:
            bounds = {
                "x_min": round(float(self.xs[xs_idx.min()]), 2),
                "x_max": round(float(self.xs[xs_idx.max()]), 2),
                "z_min": round(float(self.zs[zs_idx.min()]), 2),
                "z_max": round(float(self.zs[zs_idx.max()]), 2),
            }
        hints: Dict[str, List[float]] = {}
        if target_pose is not None:
            j = self.forward_kinematics(target_pose)
            for k in ("head", "pelvis", "l_hand", "r_hand", "l_foot", "r_foot"):
                hints[k] = [round(float(j[k][0]), 2), round(float(j[k][1]), 2)]
        return hints, bounds

    def build_preset_wall(self, preset_key: str) -> WallSpec:
        spec = self.cfg["preset_walls"][preset_key]
        ctype = spec["cutout_type"]
        if ctype in ("rect_crouch", "rect_jump"):
            x0, x1, z0, z1 = spec["rect_bounds"]
            # Scale vertical clearance softly for petite DeepSeek child so standing still hits the beam!
            if preset_key == "act1_wall1_crouch":
                stand_head_z = float(self.forward_kinematics([2, 2, 1, 1, 0, 0])["head"][1]) + 0.14 * self.char_cfg["scale"]
                crouch_head_z = float(self.forward_kinematics([2, 0, 1, 1, 0, 0])["head"][1]) + 0.16 * self.char_cfg["scale"]
                z1 = round(0.55 * crouch_head_z + 0.45 * stand_head_z, 2)
            mask = (self.gx >= x0) & (self.gx <= x1) & (self.gz >= z0) & (self.gz <= z1)
            target_pose = spec.get("hint_pose")
        else:
            target_pose = list(spec["target_pose"])
            base = self.rasterize_character(target_pose)
            mask = self._dilate_mask(base, int(spec.get("dilation_cells", 2)))

        hints, bounds = self._summarize_cutout(mask, target_pose)
        return WallSpec(
            wall_id=preset_key,
            title=spec["title"],
            cutout_mask=mask,
            target_pose=target_pose,
            keypoint_hints=hints,
            cutout_bounds=bounds,
        )

    def sample_random_wall(self, seed: int, dilation_cells: int = 2) -> WallSpec:
        rng = np.random.default_rng(seed)
        target = [int(rng.integers(0, sz)) for sz in CHANNEL_SIZES]
        base = self.rasterize_character(target)
        mask = self._dilate_mask(base, dilation_cells)
        hints, bounds = self._summarize_cutout(mask, target)
        return WallSpec(
            wall_id=f"rand_seed_{seed}",
            title=f"随机人形墙 (seed={seed})",
            cutout_mask=mask,
            target_pose=target,
            keypoint_hints=hints,
            cutout_bounds=bounds,
        )

    # ------------------------------------------------------------------
    # Verifier 1: Hole-in-the-Wall Verification
    # ------------------------------------------------------------------
    def verify_wall_pose(self, wall: WallSpec, action: Sequence[int]) -> Dict[str, Any]:
        char_mask = self.rasterize_character(action)
        total_body = max(1, int(char_mask.sum()))
        outside_body = int((char_mask & (~wall.cutout_mask)).sum())
        overlap = int((char_mask & wall.cutout_mask).sum())
        union = max(1, int((char_mask | wall.cutout_mask).sum()))

        collision_ratio = outside_body / total_body
        iou = overlap / union
        # Strict pass: <= 2.5% grazing pixels (absorbs grid discretization)
        passed = collision_ratio <= 0.025

        reward = (15.0 if passed else -10.0) + 10.0 * iou - 25.0 * collision_ratio
        if wall.target_pose is not None:
            exact_matches = sum(1 for a, b in zip(action, wall.target_pose) if int(a) == int(b))
            reward += 1.5 * (exact_matches / 6.0)

        event = "PASS_WALL" if passed else "RAGDOLL_SPLASH"
        return {
            "passed": passed,
            "event": event,
            "reward": round(float(reward), 4),
            "collision_ratio": round(float(collision_ratio), 4),
            "silhouette_iou": round(float(iou), 4),
            "action": [int(x) for x in action],
            "control_rig": self.decode_action_values(action),
        }

    # ------------------------------------------------------------------
    # Verifier 2: Viral Dance Verification (闪身步 & 狗熊哆嗦毛)
    # ------------------------------------------------------------------
    def get_dance_sequence(self, dance_key: str) -> Tuple[str, float, List[List[int]]]:
        d = self.cfg["dance_references"][dance_key]
        return d["title"], float(d["beat_dt"]), [list(p) for p in d["sequence"]]

    def verify_dance_step(
        self,
        dance_key: str,
        step_idx: int,
        action: Sequence[int],
        prev_action: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Verify 1 beat of a viral dance with anti-reward-hacking velocity/shake bonus."""
        _, _, seq = self.get_dance_sequence(dance_key)
        t = min(step_idx, len(seq) - 1)
        target = seq[t]
        act = [int(x) for x in action]

        # 1. Normalized per-channel pose accuracy
        errs = [abs(act[i] - target[i]) / max(1, CHANNEL_SIZES[i] - 1) for i in range(6)]
        pose_score = 1.0 - float(np.mean(errs))
        exact_cnt = sum(1 for i in range(6) if act[i] == target[i])

        # 2. Anti-Reward-Hacking: Dynamic direction/shake velocity matching!
        # Rewards matching the *change* from beat t-1 -> t (critical for Bear Shake & Flash Step!)
        vel_score = 0.0
        if t > 0 and prev_action is not None:
            prev_t = seq[t - 1]
            vel_hits = 0
            vel_active = 0
            for i in range(6):
                target_delta = target[i] - prev_t[i]
                if target_delta != 0:
                    vel_active += 1
                    act_delta = act[i] - int(prev_action[i])
                    if (target_delta > 0 and act_delta > 0) or (target_delta < 0 and act_delta < 0):
                        vel_hits += 1
            if vel_active > 0:
                vel_score = vel_hits / vel_active
            else:
                # Hold/freeze beat (e.g. Flash Side-Step freeze frame)
                still = sum(1 for i in range(6) if act[i] == int(prev_action[i]))
                vel_score = still / 6.0

        reward = 3.0 * pose_score + 2.0 * vel_score + (1.5 if exact_cnt == 6 else 0.0) - 1.2
        return {
            "step": t,
            "pose_score": round(pose_score, 4),
            "vel_score": round(vel_score, 4),
            "exact_channels": exact_cnt,
            "reward": round(float(reward), 4),
            "action": act,
            "target": target,
            "control_rig": self.decode_action_values(act),
        }

    # ------------------------------------------------------------------
    # Unified Prompts (Used by BOTH DeepSeek-1.5B GRPO & Antigravity/Codex)
    # ------------------------------------------------------------------
    def format_wall_prompt(self, wall: WallSpec) -> str:
        b = wall.cutout_bounds
        hint_lines = []
        for k in ("head", "pelvis", "l_hand", "r_hand"):
            if k in wall.keypoint_hints:
                x, z = wall.keypoint_hints[k]
                hint_lines.append(f"{k}=({x:+.2f}m,{z:.2f}m)")
        hints_str = " | ".join(hint_lines) if hint_lines else "仅看墙洞范围"

        return (
            f"你是《墙来了》AI角色({self.char_cfg['display_name']}, 身高{self.char_cfg['height_m']}m)。"
            "请设置6通道骨骼姿势穿过迎面而来的墙洞，碰墙会触发Ragdoll拍飞落水！\n"
            f"关卡: {wall.title}\n"
            f"墙洞范围: x=[{b['x_min']:+.2f}m, {b['x_max']:+.2f}m], z=[{b['z_min']:.2f}m, {b['z_max']:.2f}m]\n"
            f"洞口推荐关键点: {hints_str}\n"
            "6通道控制编码:\n"
            "  ch0 横移pelvis_x: 0大左(-0.95) 1小左(-0.48) 2中(0) 3小右(+0.48) 4大右(+0.95)\n"
            "  ch1 蹲跳pelvis_z: 0深蹲 1微屈 2站立 3跃起\n"
            "  ch2 侧倾spine_roll: 0左倾(-26°) 1直立(0°) 2右倾(+26°)\n"
            "  ch3 拧肩chest_yaw: 0左拧(-34°) 1正对(0°) 2右拧(+34°)\n"
            "  ch4 左臂left_arm: 0放下 1平举 2高举 3抱胸\n"
            "  ch5 右臂right_arm: 0放下 1平举 2高举 3抱胸\n"
            "输出6位动作编码:"
        )

    def format_dance_prompt(self, dance_key: str, step_idx: int, prev_action: Sequence[int]) -> str:
        d = self.cfg["dance_references"][dance_key]
        title, beat_dt, seq = d["title"], float(d["beat_dt"]), d["sequence"]
        cues = d.get("cues") or []
        cue_str = cues[step_idx] if step_idx < len(cues) else f"Beat {step_idx + 1}"
        prev_str = "".join(str(int(x)) for x in prev_action)
        return (
            f"你是AI舞者({self.char_cfg['display_name']})。当前热梗舞蹈任务: {title} (每拍={beat_dt}s)。\n"
            f"当前拍数: {step_idx + 1}/{len(seq)} | 当前鼓点提示: {cue_str} | 上一拍6通道动作: {prev_str}\n"
            "请按节拍输出本拍6通道骨骼动作(ch0横移0-4, ch1蹲跳0-3, ch2侧倾0-2, ch3拧肩0-2, ch4左臂0-3, ch5右臂0-3):\n"
            "输出6位动作编码:"
        )

    @staticmethod
    def _smoothstep(u: float) -> float:
        u = max(0.0, min(1.0, u))
        return u * u * (3.0 - 2.0 * u)

    def interpolate_ue5_60fps(self, frames: List[Dict[str, Any]], fps: int = 60) -> List[Dict[str, Any]]:
        """Generate continuous 60 FPS Control Rig curves from discrete beat decisions.

        Prevents robotic frame-snapping in UE5 while strictly following the AI's
        per-beat 6-channel targets, and drives natural Chaos Cloth / KawaiiPhysics inertia.
        """
        valid = [f for f in frames if "control_rig" in f]
        if not valid:
            return []

        out: List[Dict[str, Any]] = []
        t_cur = 0.0
        dt_frame = 1.0 / fps
        rig_keys = list(valid[0]["control_rig"].keys())

        for i, fr in enumerate(valid):
            dur = float(fr.get("beat_dt", 0.5))
            n_sub = max(2, int(round(dur * fps)))
            cur_rig = fr["control_rig"]
            prev_rig = valid[i - 1]["control_rig"] if i > 0 else cur_rig

            for s in range(n_sub):
                # Smooth transition over first 70% of beat, hold brief crisp accent for last 30%
                u = self._smoothstep(min(1.0, (s + 1) / max(1.0, n_sub * 0.72)))
                interp = {
                    k: round(prev_rig[k] + (cur_rig[k] - prev_rig[k]) * u, 4)
                    for k in rig_keys
                }
                out.append(
                    {
                        "t": round(t_cur, 4),
                        "beat_index": i,
                        "phase": fr.get("phase", fr.get("wall_id", "stage")),
                        "event": fr.get("event", "DANCE_BEAT"),
                        "control_rig": interp,
                    }
                )
                t_cur += dt_frame
        return out

    def export_ue5_sequence(self, agent_name: str, act_name: str, frames: List[Dict[str, Any]], out_path: str | Path) -> Path:
        subframes = self.interpolate_ue5_60fps(frames, fps=60)
        payload = {
            "meta": {
                "agent": agent_name,
                "character": self.character_key,
                "character_height_m": self.char_cfg["height_m"],
                "act_name": act_name,
                "beat_count": len(frames),
                "fps_60_frame_count": len(subframes),
                "ue5_scale_note": "Multiply meters by 100.0 for UE5 Control Rig centimeters. Use `frames_60fps` for smooth playback.",
            },
            "beats": frames,
            "frames_60fps": subframes,
        }
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return p
