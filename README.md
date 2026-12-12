# Wall Challenge RLVR（《墙来了 + 闪身步 + 狗熊哆嗦毛》）

**双机分工架构**：
- **Mac（规划 & 框架 / 线 B）**：6 通道骨骼物理考场、Antigravity / Codex 零 API 对战接口、MediaPipe 舞蹈真值提取、2D 预演与 UE5 Control Rig 轨迹导出。
- **RTX 5070 Ti（算力主力 / 线 A + 训练）**：
  - 线 A：混元 3D（`Hunyuan3D-2mv`）多视图生成高精度白模 + Blender 无头渲染 5 视图 Clay 白模验收图；
  - 线 B：原生 BF16 + LoRA 多通道 GRPO 训练 `DeepSeek-R1-Distill-Qwen-1.5B` 同时学会「过墙 + 闪身步 + 狗熊哆嗦毛」。

> 给 5070 Ti 新会话的完整执行手册与脚本全部位于 [`5070ti_tasks/HANDOFF_5070TI.md`](5070ti_tasks/HANDOFF_5070TI.md)。

## 项目文件一览

| 文件 / 目录 | 用途 |
|---|---|
| `refs/turnarounds/` | 已切分好的正/侧/背正交 A-Pose 三视图（GPT 成人形态 + DeepSeek 幼儿形态） |
| `5070ti_tasks/HANDOFF_5070TI.md` | **发给 5070 Ti 机器新会话的完整任务书** |
| `5070ti_tasks/generate_whitemesh_hunyuan3d.py` | 5070 Ti 一键调用 `Hunyuan3D-2mv` 产出高精度 `.glb/.obj` 白模 |
| `5070ti_tasks/render_whitemesh_turnaround.py` | Blender 无头脚本，一键输出 5 视图（正/45°/侧/背/脸部特写）Clay 白模验收图 |
| `wall_config.json` | 1:1 米制舞台、角色身高（1.68m / 1.15m）、6 通道骨骼手柄、3 幕关卡与舞蹈真值配置 |
| `wall_env.py` | 6 通道骨骼运动学 + 像素级墙洞碰撞/IoU Verifier + 防投机舞蹈速度匹配 Verifier + UE5 JSON 导出 |
| `wall_cli.py` | **Antigravity / Codex 零 API 参战接口**（读墙洞预览 PNG + 提交 6 位动作码） |
| `extract_dance_ref.py` | MediaPipe Pose 离线视频转 6 通道舞蹈真值脚本（支持导入真实闪身步/狗熊哆嗦毛视频） |
| `train_wall_grpo.py` | 6 通道并行多任务 GRPO + LoRA 训练器（一轮训练同时学会过墙 + 闪身步 + 狗熊哆嗦毛） |
| `visualize_wall.py` | 2D 舞台 + 裙摆/长发摆动示意 + 6 通道手柄 HUD + 落水特效渲染器 |
| `run_three_acts_demo.py` | 完整 3 幕剧本预演与 UE5 JSON 导出脚本 |

## 快速上手（线 B：零 API 让 Antigravity / Codex 参战）

```bash
# 1. 启动 GPT 成人形态的第 1 幕挑战（第 1 堵蹲墙 + 第 2 堵复杂 Pose 墙）
python wall_cli.py --start --agent gpt_adult_codex --character gpt_adult

# 2. Agent 查看终端打印的墙洞预览图 PNG 与结构化坐标，然后提交 6 位动作码
python wall_cli.py --submit 201100 --agent gpt_adult_codex
python wall_cli.py --submit 310121 --agent gpt_adult_codex
```
完成后自动导出 UE5 轨迹 JSON 与 2D 验证动图到 `outputs/cli_sessions/`。
