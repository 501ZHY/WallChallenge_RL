"""6-Channel Multi-Task GRPO + LoRA Trainer (Hole-in-the-Wall + 闪身步 + 狗熊哆嗦毛).

Teaches a single 1.5B model (DeepSeek-R1-Distill-Qwen-1.5B) to control ALL 6
Control Rig channels simultaneously across three tasks:
  1. Hole-in-the-Wall (Act 1/2/3 preset walls + random generalization walls)
  2. 闪身步 (Flash Side-Step beat-synced sequence)
  3. 狗熊哆嗦毛 (Bear Shake high-frequency alternating torso twist)

How 6-Channel Factorized Policy works without modifying HF model architecture:
  For any state prompt `s`, we evaluate 6 short channel queries `[s + " C0=", ..., s + " C5="]`
  in ONE batched forward pass, extracting logits for digit tokens `0..4`.
  Joint action log-prob is simply:
      log pi(a_0..a_5 | s) = sum_{k=0..5} log pi(a_k | s, Ck)
  This keeps 100% standard HuggingFace LoRA weights and uses zero-extra-VRAM KL
  via `model.disable_adapter()`.

Usage (RTX 5070 Ti native BF16):
  python train_wall_grpo.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
      --no-4bit --mini-batch-size 16 --group-size 6 --updates 150 --out-dir outputs/wall_grpo_5070ti

Usage (Mac/CPU dry-run verification):
  python train_wall_grpo.py --dry-run --updates 12 --group-size 6
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from wall_env import CHANNEL_SIZES, WallChallengeEnv


@dataclass
class MultiChannelStep:
    prompt: str
    actions: List[int]        # length 6
    old_log_prob: float       # sum of 6 channel log-probs
    ref_log_prob: float       # sum of 6 reference log-probs
    reward: float
    advantage: float = 0.0


def compute_group_advantages(episodes_steps: List[List[MultiChannelStep]], episodes_rewards: List[float], gamma: float = 0.95) -> List[MultiChannelStep]:
    """GRPO group-relative advantage + discounted step credit assignment."""
    r_arr = np.array(episodes_rewards, dtype=np.float64)
    mean_r = float(np.mean(r_arr))
    std_r = float(np.std(r_arr))

    flat: List[MultiChannelStep] = []
    step_rets: List[float] = []
    for steps in episodes_steps:
        run = 0.0
        rets = [0.0] * len(steps)
        for t in reversed(range(len(steps))):
            run = steps[t].reward + gamma * run
            rets[t] = run
        for st, g in zip(steps, rets):
            flat.append(st)
            step_rets.append(g)

    if not flat:
        return []

    ret_arr = np.array(step_rets, dtype=np.float64)
    rm, rs = float(np.mean(ret_arr)), float(np.std(ret_arr))

    cursor = 0
    for steps, ep_r in zip(episodes_steps, episodes_rewards):
        a_traj = (ep_r - mean_r) / (std_r + 1e-8)
        for st in steps:
            a_step = (step_rets[cursor] - rm) / (rs + 1e-8)
            st.advantage = float(0.65 * a_traj + 0.35 * a_step)
            cursor += 1
    return flat


class SixChannelLoRAPolicy:
    """Standard HuggingFace causal LM + LoRA controlling 6 discrete skeletal channels."""

    def __init__(
        self,
        model_id: str,
        lora_r: int = 16,
        lora_alpha: int = 32,
        load_in_4bit: bool = False,
        lr: float = 3e-5,
    ):
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quant_cfg = None
        if load_in_4bit and torch.cuda.is_available():
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )

        base = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quant_cfg,
            device_map="auto" if torch.cuda.is_available() else None,
            torch_dtype=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16,
        )
        if quant_cfg is not None:
            base = prepare_model_for_kbit_training(base)

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.model = get_peft_model(base, lora_cfg)
        self.model.print_trainable_parameters()

        # Token IDs for digits '0'..'4'
        self.digit_ids = [self.tokenizer.encode(str(d), add_special_tokens=False)[-1] for d in range(5)]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _channel_logits_batch(self, prompts: List[str], disable_lora: bool = False):
        """Return list of 6 tensors [B, CHANNEL_SIZES[k]] in one batched GPU forward pass."""
        torch = self.torch
        bsz = len(prompts)
        expanded = [f"{p} C{k}=" for p in prompts for k in range(6)]
        enc = self.tokenizer(expanded, return_tensors="pt", padding=True).to(self.device)
        last_idx = enc["attention_mask"].sum(dim=1) - 1

        if disable_lora:
            with self.model.disable_adapter():
                out = self.model(**enc)
        else:
            out = self.model(**enc)

        row_idx = torch.arange(len(expanded), device=self.device)
        digit_logits = out.logits[row_idx, last_idx, :][:, self.digit_ids].float()  # [B*6, 5]
        digit_logits = digit_logits.view(bsz, 6, 5)
        return [digit_logits[:, k, : CHANNEL_SIZES[k]] for k in range(6)]

    def sample_6ch(self, prompt: str, temperature: float = 1.0, greedy: bool = False) -> Tuple[List[int], float, float]:
        torch = self.torch
        self.model.eval()
        with torch.inference_mode():
            ch_logits = self._channel_logits_batch([prompt], disable_lora=False)
            ref_logits = self._channel_logits_batch([prompt], disable_lora=True)

            actions: List[int] = []
            old_lp_sum = 0.0
            ref_lp_sum = 0.0
            for k in range(6):
                lg = ch_logits[k][0] / max(1e-4, temperature)
                lp = torch.log_softmax(lg, dim=-1)
                if greedy:
                    a = int(torch.argmax(lp).item())
                else:
                    a = int(torch.distributions.Categorical(logits=lg).sample().item())
                actions.append(a)
                old_lp_sum += float(lp[a].item())
                ref_lp_sum += float(torch.log_softmax(ref_logits[k][0], dim=-1)[a].item())
        return actions, old_lp_sum, ref_lp_sum

    def grpo_update(
        self,
        steps: List[MultiChannelStep],
        clip_eps: float = 0.2,
        kl_coef: float = 0.03,
        ent_coef: float = 0.015,
        mini_batch_size: int = 8,
        epochs: int = 2,
    ) -> Dict[str, float]:
        torch = self.torch
        self.model.train()
        idx = np.arange(len(steps))
        tot_loss, tot_kl, tot_ent, n_b = 0.0, 0.0, 0.0, 0

        for _ in range(epochs):
            np.random.shuffle(idx)
            for s0 in range(0, len(idx), mini_batch_size):
                mb = [steps[i] for i in idx[s0 : s0 + mini_batch_size]]
                prompts = [m.prompt for m in mb]
                old_lps = torch.tensor([m.old_log_prob for m in mb], dtype=torch.float32, device=self.device)
                ref_lps = torch.tensor([m.ref_log_prob for m in mb], dtype=torch.float32, device=self.device)
                advs = torch.tensor([m.advantage for m in mb], dtype=torch.float32, device=self.device)

                ch_logits = self._channel_logits_batch(prompts, disable_lora=False)
                new_lp_sum = torch.zeros(len(mb), dtype=torch.float32, device=self.device)
                ent_sum = torch.zeros(len(mb), dtype=torch.float32, device=self.device)

                for k in range(6):
                    lp_all = torch.log_softmax(ch_logits[k], dim=-1)
                    p_all = torch.exp(lp_all)
                    ak = torch.tensor([m.actions[k] for m in mb], dtype=torch.long, device=self.device)
                    new_lp_sum = new_lp_sum + lp_all.gather(1, ak.unsqueeze(1)).squeeze(1)
                    ent_sum = ent_sum - (p_all * lp_all).sum(dim=-1)

                ratio = torch.exp(new_lp_sum - old_lps)
                surr1 = ratio * advs
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advs
                policy_loss = -torch.min(surr1, surr2).mean()

                log_r = ref_lps - new_lp_sum
                kl = (torch.exp(log_r) - log_r - 1.0).mean()
                entropy = (ent_sum / 6.0).mean()

                loss = policy_loss + kl_coef * kl - ent_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                tot_loss += float(loss.item())
                tot_kl += float(kl.item())
                tot_ent += float(entropy.item())
                n_b += 1

        d = max(1, n_b)
        return {"loss": round(tot_loss / d, 4), "kl": round(tot_kl / d, 4), "entropy": round(tot_ent / d, 4)}

    def save_lora(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out_dir))
        self.tokenizer.save_pretrained(str(out_dir))


class DryRunSixChannelPolicy:
    """Fast CPU tabular 6-channel policy to verify Multi-Task GRPO convergence in seconds."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.table: Dict[str, List[np.ndarray]] = {}

    def _get(self, prompt: str) -> List[np.ndarray]:
        if prompt not in self.table:
            self.table[prompt] = [np.zeros(sz, dtype=np.float64) for sz in CHANNEL_SIZES]
        return self.table[prompt]

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x))
        return e / np.sum(e)

    def sample_6ch(self, prompt: str, temperature: float = 1.0, greedy: bool = False):
        vecs = self._get(prompt)
        actions, old_lp, ref_lp = [], 0.0, 0.0
        for k, v in enumerate(vecs):
            p = self._softmax(v / max(1e-4, temperature))
            a = int(np.argmax(p)) if greedy else int(self.rng.choice(len(p), p=p))
            actions.append(a)
            old_lp += math.log(p[a] + 1e-12)
            ref_lp += math.log(1.0 / len(p))
        return actions, old_lp, ref_lp

    def grpo_update(self, steps: List[MultiChannelStep], **_):
        ents = []
        for s in steps:
            vecs = self._get(s.prompt)
            for k, v in enumerate(vecs):
                p = self._softmax(v)
                oh = np.zeros_like(p)
                oh[s.actions[k]] = 1.0
                v += 0.25 * s.advantage * (oh - p)
                ents.append(float(-np.sum(p * np.log(p + 1e-12))))
        return {"loss": round(-float(np.mean([s.advantage for s in steps])), 4), "kl": 0.01, "entropy": round(float(np.mean(ents)), 3)}

    def save_lora(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "dry_run_ok.txt").write_text(f"states={len(self.table)}\n", encoding="utf-8")


def rollout_task_group(env: WallChallengeEnv, policy, task_type: str, update_idx: int, group_size: int, temp: float):
    ep_steps_list: List[List[MultiChannelStep]] = []
    ep_rewards: List[float] = []
    passes = 0

    if task_type == "wall":
        # Mix Act 1/3 preset walls with random walls for generalization
        preset_keys = ["act1_wall1_crouch", "act1_wall2_complex_pose", "act3_bonus_jump"]
        if update_idx % 2 == 0:
            wall = env.build_preset_wall(preset_keys[(update_idx // 2) % len(preset_keys)])
        else:
            wall = env.sample_random_wall(seed=2000 + update_idx)
        prompt = env.format_wall_prompt(wall)

        for _ in range(group_size):
            act, old_lp, ref_lp = policy.sample_6ch(prompt, temperature=temp)
            res = env.verify_wall_pose(wall, act)
            if res["passed"]:
                passes += 1
            ep_steps_list.append([MultiChannelStep(prompt, act, old_lp, ref_lp, res["reward"])])
            ep_rewards.append(res["reward"])
        label = f"WALL({wall.wall_id[:16]})"
    else:
        # Viral dance rollout: shanshenbu or gouxiong_duosuomao
        _, _, seq = env.get_dance_sequence(task_type)
        for _ in range(group_size):
            prev_act = [2, 2, 1, 1, 0, 0]
            steps: List[MultiChannelStep] = []
            tot_r = 0.0
            exact_beats = 0
            for t in range(len(seq)):
                prompt = env.format_dance_prompt(task_type, t, prev_act)
                act, old_lp, ref_lp = policy.sample_6ch(prompt, temperature=temp)
                res = env.verify_dance_step(task_type, t, act, prev_action=prev_act)
                steps.append(MultiChannelStep(prompt, act, old_lp, ref_lp, res["reward"]))
                tot_r += res["reward"]
                if res["pose_score"] >= 0.85:
                    exact_beats += 1
                prev_act = act
            if exact_beats >= int(0.75 * len(seq)):
                passes += 1
            ep_steps_list.append(steps)
            ep_rewards.append(tot_r)
        label = f"DANCE({task_type})"

    return ep_steps_list, ep_rewards, passes / max(1, group_size), label


def main():
    parser = argparse.ArgumentParser(description="6-Channel Multi-Task GRPO Trainer (Wall + Viral Dances)")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    parser.add_argument("--character", default="deepseek_child")
    parser.add_argument("--updates", type=int, default=150)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--mini-batch-size", type=int, default=16)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--save-every", type=int, default=30)
    parser.add_argument("--out-dir", default="outputs/wall_grpo")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = WallChallengeEnv(character=args.character)

    if args.dry_run:
        print("=== Running 6-Channel Multi-Task GRPO in --dry-run CPU mode ===")
        policy = DryRunSixChannelPolicy(seed=0)
    else:
        policy = SixChannelLoRAPolicy(model_id=args.model, load_in_4bit=not args.no_4bit, lr=args.lr)

    policy.save_lora(out_dir / "ckpt_step_000")
    task_cycle = ["wall", "shanshenbu", "gouxiong_duosuomao"]
    metrics = []
    t0 = time.time()

    for upd in range(1, args.updates + 1):
        task_type = task_cycle[(upd - 1) % len(task_cycle)]
        temp = max(0.55, 1.05 - 0.5 * (upd / max(1, args.updates)))

        ep_steps, ep_rews, pass_rate, label = rollout_task_group(env, policy, task_type, upd, args.group_size, temp)
        flat_steps = compute_group_advantages(ep_steps, ep_rews)
        stats = policy.grpo_update(flat_steps, mini_batch_size=args.mini_batch_size)

        avg_r = float(np.mean(ep_rews))
        best_r = float(np.max(ep_rews))
        metrics.append({"update": upd, "task": label, "pass_rate": round(pass_rate, 3), "avg_reward": round(avg_r, 2), **stats})
        print(
            f"[Upd {upd:3d}/{args.updates}] {label:24s} | pass={pass_rate*100:5.1f}% | "
            f"avgR={avg_r:+6.2f} bestR={best_r:+6.2f} | loss={stats['loss']:+.4f} ent={stats['entropy']:.3f}",
            flush=True,
        )
        if upd % args.save_every == 0:
            policy.save_lora(out_dir / f"ckpt_step_{upd:03d}")

    policy.save_lora(out_dir / "ckpt_final")
    (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s! Checkpoints saved to: {out_dir}")


if __name__ == "__main__":
    main()
