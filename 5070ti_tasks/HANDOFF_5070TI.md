# RTX 5070 Ti 专属任务书（线 A 白模生成 + 线 B 强化学习训练）

> 将本文件连同仓库发给 **5070 Ti 主机上的新会话（Antigravity 本地会话）**，让它直接按步骤执行即可。

---

## 任务总览

这台 **RTX 5070 Ti (16GB, Blackwell `sm_120`)** 负责本项目最吃显存与算力的两大环节：
1. **线 A（角色高精度白模生成与验收）**：用 **腾讯混元 3D（Hunyuan3D-2mv 多视图）** 基于已切好的正/侧/背 A-Pose 三视图，分别生成 **GPT 成人形态** 与 **DeepSeek 幼儿形态** 的高精度白模 `.glb/.obj`，并用 Blender 渲染「正面 / 45° / 侧面 / 背面 / 脸部特写」中性灰 Clay 白模检验图发给用户验收。
2. **线 B（《墙来了 + 闪身步 + 狗熊哆嗦毛》多通道 GRPO 训练）**：在白模验收推进的同时或之后，拉取线 B 代码，用原生 BF16 + LoRA 训练 `DeepSeek-R1-Distill-Qwen-1.5B` 同时学会「过墙 + 闪身步 + 狗熊哆嗦毛」。

---

## 阶段 A：混元 3D（Hunyuan3D-2mv）高精度白模生成 & Blender 白模验收图

### A1. 核对已准备好的正交 A-Pose 三视图输入
仓库内已附带严格对齐并切分好的三视图（无需重切）：
- **GPT 成人形态（6.5 头身，目标身高 `1.68m`）**：
  - `refs/turnarounds/gpt_adult_front.png`
  - `refs/turnarounds/gpt_adult_side.png`
  - `refs/turnarounds/gpt_adult_back.png`
- **DeepSeek 幼儿形态（4.2 头身，目标身高 `1.15m`）**：
  - `refs/turnarounds/deepseek_child_front.png`
  - `refs/turnarounds/deepseek_child_side.png`
  - `refs/turnarounds/deepseek_child_back.png`

### A2. 安装 5070 Ti 专用环境（CUDA 12.8+）
```powershell
# 建议建独立虚拟环境 .venv_hy3d
python -m venv .venv_hy3d
.\.venv_hy3d\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 拉取并安装腾讯混元 3D-2
git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git
cd Hunyuan3D-2
..\.venv_hy3d\Scripts\python.exe -m pip install -r requirements.txt
..\.venv_hy3d\Scripts\python.exe -m pip install -e .
..\.venv_hy3d\Scripts\python.exe -m pip install rembg onnxruntime pillow
cd ..
```
*(若国内下载 HF 模型慢，运行前设置 `$env:HF_ENDPOINT="https://hf-mirror.com"`。)*

### A3. 一键生成两个角色的高精度白模（`.glb` + `.obj`）
```powershell
.\.venv_hy3d\Scripts\python.exe 5070ti_tasks\generate_whitemesh_hunyuan3d.py `
  --character all `
  --steps 50 `
  --octree-res 380 `
  --out-dir outputs/whitemesh
```
- 预计耗时：5070 Ti 上每个角色约 **1~2 分钟**。
- 产出文件：
  - `outputs/whitemesh/gpt_adult_whitemesh.glb` / `.obj`
  - `outputs/whitemesh/deepseek_child_whitemesh.glb` / `.obj`
- *(如果首次生成某个角度有融合瑕疵，可换 `--seed 102` / `202` 或调整 `--guidance 6.5` 重跑挑最优一版，也可测试 `--single-view` 对照。)*

### A4. 用 Blender 自动渲染 5 视图白模（Clay）检验图发给用户验收
```powershell
# GPT 成人形态白模验收图（含正面/45°/侧面/背面/脸部特写）
blender --background --python 5070ti_tasks\render_whitemesh_turnaround.py -- `
  --mesh outputs\whitemesh\gpt_adult_whitemesh.glb `
  --out outputs\whitemesh\gpt_adult_clay_review.png `
  --target-height 1.68

# DeepSeek 幼儿形态白模验收图
blender --background --python 5070ti_tasks\render_whitemesh_turnaround.py -- `
  --mesh outputs\whitemesh\deepseek_child_whitemesh.glb `
  --out outputs\whitemesh\deepseek_child_clay_review.png `
  --target-height 1.15
```
**验收标准（给用户看图确认）**：
1. 剪影、头身比（GPT 6.5 头身 vs DeepSeek 4.2 头身）是否还原；
2. 关键特征件是否立体清晰：GPT 的弯龙角、龙翼、带刺龙尾、高开叉礼服垂袖；DeepSeek 的呆毛、女仆头箍、鲸鱼耳鳍、蓬松女仆裙、光滑鲸鱼尾；
3. **验收通过后进入 Blender 分件与 UE5 准备**（务必分件，避免物理穿模）：
   - **脸部 & 主体素体**：对齐标准二次元拓扑素体以保留 52 ARKit 表情形变键与干净脸部 SDF 法线；
   - **独立装饰件**：龙角 / 龙翼 / 龙尾 / 鲸鱼尾 / 鲸鱼耳鳍 / OpenAI 银饰；
   - **独立物理件**：长发拆 6~8 束挂骨骼链（UE5 `KawaiiPhysics`）；裙摆与垂袖拆独立干净布料网格（UE5 `Chaos Cloth` + `Backstop` 防穿模）。

---

## 阶段 B：5070 Ti 运行《墙来了 + 闪身步 + 狗熊哆嗦毛》多通道 GRPO 训练

当线 B 的 `train_wall_grpo.py` 准备就绪后，在本机用原生 BF16 直接开训（约 **5~10 分钟**即可收敛）：

```powershell
# 1. 建/复用 CUDA 12.8 PyTorch 训练环境
python -m venv .venv_rl
.\.venv_rl\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv_rl\Scripts\python.exe -m pip install transformers peft accelerate huggingface_hub numpy matplotlib pillow

# 2. 训练三合一多通道大肥鱼（过墙 + 闪身步 + 狗熊哆嗦毛）
.\.venv_rl\Scripts\python.exe train_wall_grpo.py `
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B `
  --no-4bit `
  --mini-batch-size 16 `
  --group-size 6 `
  --updates 150 `
  --lr 3e-5 `
  --save-every 30 `
  --out-dir outputs/wall_grpo_5070ti

# 3. 用训练好的大肥鱼跑完整 3 幕演出并导出 UE5 JSON + 2D 验证动图
.\.venv_rl\Scripts\python.exe run_three_acts_demo.py `
  --rl-lora outputs/wall_grpo_5070ti/ckpt_final
```

---

## 阶段 C：UE5 二次元 NPR 细看级 Shader 要点清单

模型拆件绑骨进 UE5 后，按以下清单调 Shader，确保特写禁得住细看：
- **脸部**：禁用写实鼻梁阴影，接入 **Face SDF 阴影贴图** + 眼球视差折射（Parallax Eye）；
- **描边**：背面法线挤出（Inverted Hull），顶点色 R 通道压薄鼻尖/脸颊线条，加深裙摆/龙翼主轮廓；
- **头发**：Kajiya-Kay 各向异性天使环高光（GPT 银白泛淡紫珠光，DeepSeek 蓝发泛深海青蓝光晕）；
- **服装与异形件**：GPT 白礼服丝绸 Fuzz + 银饰高光 MatCap + 龙鳞凹凸法线；DeepSeek 深蓝裙绒面 Rim Light + 烫金海浪纹 Metallic 遮罩 + 鲸尾 Clear Coat 半湿光泽；
- **墙体碰撞防穿模**：每堵墙做成 `35cm` 厚实心泡沫墙，洞口四周拼 `4~6` 个简单 Box Collision 供 `Chaos Cloth` / `KawaiiPhysics` 碰撞，穿墙失败瞬间切 `Ragdoll` 拍飞入水触发 Niagara 水花。
