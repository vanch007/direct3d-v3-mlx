#!/usr/bin/env python3
"""Accurate steady-state memory & latency tier benchmark for Direct3D-V3 Pure MLX."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from direct3d_mlx.config import resolve_models_root
from direct3d_mlx.kernels.metal_voxel import mesh_patches_mlx
from direct3d_mlx.memory import clear_mlx_memory, get_rss_gb, quantize_linear_layers
from direct3d_mlx.models.dinov3 import DINOv3FeatureExtractorMLX
from direct3d_mlx.models.sparse_dit import SparseDiTMLX
from direct3d_mlx.schedulers.samplers import sample_x0
from direct3d_mlx.utils.image import prepare_image
from direct3d_mlx.utils.mesh_io import load_coarse


def _param_gb(m) -> float:
    return sum(v.nbytes for _, v in tree_flatten(m.parameters())) / 1e9


def bench_stage(
    models_root: Path,
    image_path: Path,
    mesh_path: Path,
    stage: int,
    *,
    texture: bool = False,
    quant: str = "none",
    max_tokens: int = 180_000,
    steps: int = 1,
    cfg: float = 4.0,
) -> dict:
    d3d = models_root / "Direct3D-V3-1.1"
    folder = f"texture_transformers_{stage}" if texture else f"shape_transformers_{stage}"
    cfg_meta = json.loads((d3d / folder / "config.json").read_text(encoding="utf-8"))
    p_size = cfg_meta["denoiser"]["patch_size"]
    mesh = load_coarse(mesh_path)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    clear_mlx_memory()
    mx.reset_peak_memory()
    t_vox = time.perf_counter()
    coords_np = mesh_patches_mlx(verts, faces, stage, p_size, max_tokens)
    dt_vox = time.perf_counter() - t_vox
    peak_vox = mx.get_peak_memory() / 1e9

    # Encode DINOv3
    pix = prepare_image(image_path, size=1536)
    enc = DINOv3FeatureExtractorMLX.from_pretrained(models_root / "dinov3-vith16plus", dtype=mx.bfloat16)
    quantize_linear_layers(enc, quant, group_size=64)
    mx.eval(enc.parameters())
    enc_w_gb = _param_gb(enc)
    clear_mlx_memory()
    mx.reset_peak_memory()
    t_enc = time.perf_counter()
    cond = enc(pix, cfg_meta["image_size"])
    dt_enc = time.perf_counter() - t_enc
    enc_peak_gb = mx.get_peak_memory() / 1e9
    del enc
    clear_mlx_memory()

    # Load DiT and measure steady-state inference peak (separate from FP32->BF16 load peak).
    mx.reset_peak_memory()
    t_load = time.perf_counter()
    model = SparseDiTMLX.from_safetensors(d3d / folder / "model.safetensors", cfg_meta["denoiser"], dtype=mx.bfloat16)
    quantize_linear_layers(model, quant, group_size=64)
    mx.eval(model.parameters())
    dt_load = time.perf_counter() - t_load
    load_peak_gb = mx.get_peak_memory() / 1e9
    w_gb = _param_gb(model)

    clear_mlx_memory()
    mx.reset_peak_memory()
    t_dit = time.perf_counter()
    out = sample_x0(
        model,
        coords_np,
        cond,
        patch_size=p_size,
        steps=steps,
        guidance_scale=cfg,
        cfg_interval=(0.0, 1.0) if cfg > 1.0 else (0.5, 0.5),
        seed=2026,
        resolution=stage,
        time_shift=2.0 if texture else 1.0,
    )
    mx.eval(out)
    dt_dit = time.perf_counter() - t_dit
    infer_peak_gb = mx.get_peak_memory() / 1e9
    rss_gb = get_rss_gb()
    del out, cond, model
    clear_mlx_memory()

    row = {
        "stage": f"{'tex' if texture else 'shape'}_{stage}",
        "quant": quant,
        "max_tokens": max_tokens,
        "tokens": int(len(coords_np)),
        "steps_probed": steps,
        "cfg": cfg,
        "vox_s": round(dt_vox, 3),
        "vox_peak_gb": round(peak_vox, 3),
        "enc_s": round(dt_enc, 3),
        "enc_weight_gb": round(enc_w_gb, 3),
        "enc_infer_peak_gb": round(enc_peak_gb, 3),
        "dit_load_s": round(dt_load, 2),
        "dit_load_peak_gb": round(load_peak_gb, 3),
        "dit_weight_gb": round(w_gb, 3),
        "dit_step_s": round(dt_dit / steps, 2),
        "dit_infer_peak_gb": round(infer_peak_gb, 3),
        "rss_hwm_gb": round(rss_gb, 3),
        "est_15step_s": round((dt_dit / steps) * 15, 1),
    }
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--mesh-512", type=Path, required=True)
    p.add_argument("--mesh-1024", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--include-1536", action="store_true")
    p.add_argument("--quants", nargs="+", default=["none", "q8", "q4"])
    args = p.parse_args()
    root = resolve_models_root(args.models_dir)
    results = []

    import subprocess
    # Run each probe in a clean subprocess so macOS rss_hwm reflects that single config accurately.
    if "--worker" in sys.argv:
        return

    jobs = []
    for q in args.quants:
        jobs.append((512, False, q, 180_000, args.mesh_512, 4.0))
        jobs.append((1024, False, q, 180_000, args.mesh_1024, 4.0))
        jobs.append((1024, True, q, 180_000, args.mesh_1024, 2.0))
    if args.include_1536:
        for q in ("none", "q8", "q4"):
            jobs.append((1536, False, q, 180_000, args.mesh_1024, 4.0))

    for stage, tex, q, mt, mp, cfg in jobs:
        code = (
            "import sys; sys.path.insert(0, %r); from pathlib import Path; "
            "from scripts.bench_tiers import bench_stage; "
            "bench_stage(Path(%r), Path(%r), Path(%r), %d, texture=%r, quant=%r, max_tokens=%d, steps=1, cfg=%r)"
            % (str(Path(__file__).resolve().parent.parent), str(root), str(args.image), str(mp), stage, tex, q, mt, cfg)
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        for line in proc.stdout.strip().splitlines():
            if line.startswith("{"):
                results.append(json.loads(line))
                print(line, flush=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} rows -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
