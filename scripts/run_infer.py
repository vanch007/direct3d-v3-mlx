#!/usr/bin/env python3
"""CLI runner and benchmark harness for Direct3D-V3 Pure MLX."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from direct3d_mlx import Direct3DV3MLXPipeline, VecShapeMLXPipeline
from direct3d_mlx.config import DEFAULT_MAX_TOKENS, DEFAULT_TARGET_FACES, RESOLUTIONS, resolve_models_root
from direct3d_mlx.memory import MemoryProfiler


def main() -> None:
    p = argparse.ArgumentParser(description="Direct3D-V3 Pure MLX inference + profiler")
    p.add_argument("--models-dir", type=Path, default=None, help="Model directory (or set DIRECT3D_MODELS_DIR)")
    p.add_argument("--image", type=Path, required=True, help="Geometry conditioning image (RGB or normal map)")
    p.add_argument("--coarse-mesh", type=Path, default=None, help="Aligned coarse mesh (skips VecShape)")
    p.add_argument("--texture", action="store_true", help="Run texture_transformers_1024 + UV bake")
    p.add_argument("--texture-image", type=Path, default=None, help="RGB image for albedo texture")
    p.add_argument("--texture-only-mesh", type=Path, default=None, help="Texture an existing mesh directly")
    p.add_argument("--resolution", type=int, choices=RESOLUTIONS, default=1024)
    p.add_argument("--texture-size", type=int, default=2048)
    p.add_argument("--steps", type=int, default=None, help="Override steps for all active geometry stages")
    p.add_argument("--texture-steps", type=int, default=None)
    p.add_argument("--cfg", type=float, default=None)
    p.add_argument("--texture-cfg", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--target-faces", type=int, default=DEFAULT_TARGET_FACES)
    p.add_argument("--no-simplify", action="store_true")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    p.add_argument("--quant", default="none", choices=["none", "q8", "q4"])
    p.add_argument("--resident", action="store_true", help="Keep stage models resident instead of offloading")
    p.add_argument("--no-metal-attn", action="store_true", help="Use per-window SDPA reference instead of Metal kernel")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--intermediates-dir", type=Path, default=None)
    p.add_argument("--report-json", type=Path, default=None)
    args = p.parse_args()

    models_root = resolve_models_root(args.models_dir)
    offload = not args.resident
    target_faces = None if args.no_simplify else args.target_faces

    pipe = Direct3DV3MLXPipeline(
        models_root=models_root,
        dtype=args.dtype,
        quant=args.quant,
        offload=offload,
        use_metal_attn=not args.no_metal_attn,
    )

    coarse = args.coarse_mesh
    vec_summary = None
    if coarse is None and args.texture_only_mesh is None:
        vprof = MemoryProfiler()
        vpipe = VecShapeMLXPipeline(models_root=models_root, dtype="float16", quant=args.quant, offload=offload)
        coarse_mesh = vpipe(args.image, seed=args.seed, profiler=vprof)
        vpipe.release()
        coarse = coarse_mesh
        vec_summary = vprof.summary()

    if args.texture_only_mesh is not None:
        prof = MemoryProfiler()
        tex_src = args.texture_image or args.image
        mesh = pipe.texture_mesh(
            tex_src,
            args.texture_only_mesh,
            texture_size=args.texture_size,
            steps=args.texture_steps,
            guidance_scale=args.texture_cfg,
            seed=args.seed,
            profiler=prof,
            save_intermediates_dir=args.intermediates_dir,
        )
        summary = prof.summary()
    else:
        steps_ovr = dict.fromkeys(RESOLUTIONS, args.steps) if args.steps is not None else None
        cfg_ovr = dict.fromkeys(RESOLUTIONS, args.cfg) if args.cfg is not None else None
        mesh, summary = pipe(
            args.image,
            coarse,
            resolution=args.resolution,
            steps_override=steps_ovr,
            cfg_override=cfg_ovr,
            generate_texture=args.texture,
            texture_image=args.texture_image,
            texture_size=args.texture_size,
            texture_steps=args.texture_steps,
            texture_cfg=args.texture_cfg,
            seed=args.seed,
            max_tokens=args.max_tokens,
            target_faces=target_faces,
            save_intermediates_dir=args.intermediates_dir,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.output)
    print(f"Exported {args.output} ({len(mesh.vertices):,} verts, {len(mesh.faces):,} faces)", flush=True)

    report = {
        "mode": "resident" if args.resident else "offload",
        "quant": args.quant,
        "dtype": args.dtype,
        "resolution": args.resolution,
        "texture": args.texture,
        "max_tokens": args.max_tokens,
        "use_metal_attn": not args.no_metal_attn,
        "vecshape": vec_summary,
        "direct3d": summary,
        "output": str(args.output),
        "output_faces": int(len(mesh.faces)),
        "output_verts": int(len(mesh.vertices)),
    }
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.report_json}", flush=True)


if __name__ == "__main__":
    main()
