"""RTX 5070 Ti Automated White-Mesh Generator using Tencent Hunyuan3D-2mv (Multi-View).

Takes the aligned Front / Side / Back A-Pose turnaround PNGs and generates
high-resolution untextured white-mesh (.glb + .obj) for GPT Adult & DeepSeek Child.

Prerequisites on the RTX 5070 Ti Windows/Linux machine:
  1. PyTorch CUDA 12.8+ (Blackwell sm_120):
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  2. Clone & install Hunyuan3D-2:
     git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git
     cd Hunyuan3D-2 && pip install -r requirements.txt && pip install -e .
  3. Run this script:
     python 5070ti_tasks/generate_whitemesh_hunyuan3d.py --character all --steps 50
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

from PIL import Image


CHARACTERS: Dict[str, Dict[str, str]] = {
    "gpt_adult": {
        "front": "refs/turnarounds/gpt_adult_front.png",
        "side": "refs/turnarounds/gpt_adult_side.png",
        "back": "refs/turnarounds/gpt_adult_back.png",
        "out_name": "gpt_adult_whitemesh",
    },
    "deepseek_child": {
        "front": "refs/turnarounds/deepseek_child_front.png",
        "side": "refs/turnarounds/deepseek_child_side.png",
        "back": "refs/turnarounds/deepseek_child_back.png",
        "out_name": "deepseek_child_whitemesh",
    },
}


def remove_white_bg_if_needed(img: Image.Image, threshold: int = 245) -> Image.Image:
    """Convert pure white turnaround background into clean RGBA transparency.

    Uses rembg if installed (cleaner hair edges), otherwise falls back to
    border-connected white keying.
    """
    try:
        from rembg import remove  # type: ignore

        return remove(img.convert("RGBA"))
    except Exception:
        rgba = img.convert("RGBA")
        px = rgba.load()
        w, h = rgba.size
        for y in range(h):
            for x in range(w):
                r, g, b, a = px[x, y]
                if r >= threshold and g >= threshold and b >= threshold:
                    px[x, y] = (r, g, b, 0)
        return rgba


def generate_one(
    char_key: str,
    project_root: Path,
    out_dir: Path,
    steps: int,
    octree_resolution: int,
    guidance_scale: float,
    seed: int,
    single_view_fallback: bool = False,
) -> Path:
    import torch  # type: ignore
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline  # type: ignore

    spec = CHARACTERS[char_key]
    front_path = project_root / spec["front"]
    side_path = project_root / spec["side"]
    back_path = project_root / spec["back"]

    for p in (front_path, side_path, back_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing turnaround image: {p}")

    print(f"\n=== Generating White Mesh for [{char_key}] ===")
    t0 = time.time()

    if single_view_fallback:
        repo_id = "tencent/Hunyuan3D-2"
        subfolder = "hunyuan3d-dit-v2-0"
        image_input = remove_white_bg_if_needed(Image.open(front_path))
    else:
        repo_id = "tencent/Hunyuan3D-2mv"
        subfolder = "hunyuan3d-dit-v2-mv"
        # Hunyuan3D-2mv expects dict keys: front, left (or right), back
        image_input = {
            "front": remove_white_bg_if_needed(Image.open(front_path)),
            "left": remove_white_bg_if_needed(Image.open(side_path)),
            "back": remove_white_bg_if_needed(Image.open(back_path)),
        }

    print(f"Loading pipeline {repo_id} ({subfolder}) in float16 on CUDA...")
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        repo_id,
        subfolder=subfolder,
        variant="fp16",
        use_safetensors=True,
    )
    if torch.cuda.is_available():
        pipeline.to("cuda")

    generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)
    print(f"Running flow-matching shape generation (steps={steps}, octree={octree_resolution})...")
    mesh = pipeline(
        image=image_input,
        num_inference_steps=steps,
        octree_resolution=octree_resolution,
        guidance_scale=guidance_scale,
        generator=generator,
    )[0]

    out_dir.mkdir(parents=True, exist_ok=True)
    glb_path = out_dir / f"{spec['out_name']}.glb"
    obj_path = out_dir / f"{spec['out_name']}.obj"
    mesh.export(str(glb_path))
    mesh.export(str(obj_path))

    print(
        f"Done [{char_key}] in {time.time() - t0:.1f}s!\n"
        f"  Vertices: {len(mesh.vertices):,} | Faces: {len(mesh.faces):,}\n"
        f"  Saved GLB: {glb_path}\n"
        f"  Saved OBJ: {obj_path}"
    )
    return glb_path


def main():
    parser = argparse.ArgumentParser(description="Hunyuan3D-2mv White-Mesh Generator for RTX 5070 Ti")
    parser.add_argument("--character", choices=["all", "gpt_adult", "deepseek_child"], default="all")
    parser.add_argument("--steps", type=int, default=50, help="Diffusion steps (30 fast / 50 high detail)")
    parser.add_argument("--octree-res", type=int, default=380, help="Mesh marching-cubes resolution (256-512)")
    parser.add_argument("--guidance", type=float, default=5.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--single-view", action="store_true", help="Fallback to single front view (Hunyuan3D-2)")
    parser.add_argument("--out-dir", default="outputs/whitemesh")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / args.out_dir
    targets = list(CHARACTERS.keys()) if args.character == "all" else [args.character]

    for key in targets:
        generate_one(
            char_key=key,
            project_root=project_root,
            out_dir=out_dir,
            steps=args.steps,
            octree_resolution=args.octree_res,
            guidance_scale=args.guidance,
            seed=args.seed,
            single_view_fallback=args.single_view,
        )


if __name__ == "__main__":
    main()
