# direct3d-v3-mlx

**Apple Silicon macOS only (zero CUDA · zero `flash-attn` · zero `nvdiffrast` · zero PyTorch runtime)**

Pure **MLX + Metal + native macOS C++20** port of [DreamTechAI/Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) (v1.1 + `texture_transformers_1024`) and [DreamTechAI/VecShape](https://github.com/DreamTechAI/VecShape).

---

## Killer Use Cases

1. **Game-Ready 2M-Face Textured Characters & Props** — Generate dense `1024³` latent-free SDF meshes (simplified via `pyfqmr` to 2,000,000 faces) with baked `2048²` albedo UV atlases exported directly as self-contained `.glb` files (63 MB textured armor verified on M3 Max).
2. **Blender & Unreal Engine Rapid Prototyping** — Turn concept art + coarse blockouts (or VecShape-generated coarse meshes) into high-detail engraved armor, weapons, and props locally without renting CUDA GPUs or installing Xcode/CUDA toolkits.
3. **Offline 3D Asset Pipelines on a Mac Laptop** — Run image-to-3D geometry and albedo generation completely offline on unified memory using pure MLX and lightweight `/usr/bin/clang++` C++20 extensions, with Q4/Q8/BF16 quantization and `--offload` / `--resident` memory modes.

---

## Quick Start

Requires an Apple Silicon Mac (M1/M2/M3/M4), macOS, Python 3.12+, Command Line Tools (`/usr/bin/clang++`), and [`uv`](https://docs.astral.sh/uv/) (or standard `venv` + `pip`).

```bash
git clone https://github.com/vanch007/direct3d-v3-mlx.git
cd direct3d-v3-mlx

# 1. Create Python environment & install package
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e .

# 2. Build native macOS C++20 extensions (fill_holes, surface_cover, uv_raster)
make -C native -j8

# 3. Download model weights (set DIRECT3D_MODELS_DIR to any directory / external SSD)
export DIRECT3D_MODELS_DIR="$PWD/models"
python scripts/download_models.py --stages dinov3 d3d_512 d3d_1024 d3d_tex1024

# 4. Run 1024^3 geometry + 2048^2 albedo UV bake using a sample asset
python scripts/run_infer.py \
  --image tests_assets/6_normal.png \
  --coarse-mesh path/to/coarse.obj \
  --texture --texture-image tests_assets/6.png \
  --resolution 1024 \
  --output outputs/6_1024_tex.glb \
  --intermediates-dir outputs/6_stages \
  --report-json outputs/6_1024_report.json
```

Optional stages for `scripts/download_models.py --stages`: `d3d_1536`, `dinov2`, `birefnet`, `vecshape`.
Omit `--coarse-mesh` to run `VecShape` automatically before `Direct3D-V3`.

### Useful CLI Flags (`scripts/run_infer.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--models-dir` | `$DIRECT3D_MODELS_DIR` | Root directory for downloaded weights |
| `--resolution` | `1024` | Geometry resolution (`512`, `1024`, `1536`) |
| `--quant` | `none` | Linear layer quantization (`none`, `q8`, `q4`) |
| `--resident` | off (offload) | Keep stage models resident in unified memory instead of offloading |
| `--texture` | off | Run `texture_transformers_1024` + `xatlas` + `2048²` UV bake |
| `--max-tokens` | `180000` | Patch token cap (lower for `1536³` on smaller Macs) |
| `--target-faces` | `2000000` | Quadric decimation target (`--no-simplify` keeps raw faces) |

### Smoke Tests (No 23 GB Weight Download Required)

```bash
uv pip install pytest
python -m pytest -v
```

---

## Architecture Replacements

Every upstream CUDA extension and PyTorch runtime dependency is replaced with pure MLX, custom Metal shaders, or multithreaded macOS C++20 dylibs:

| Upstream CUDA Component | Pure MLX / macOS Native Replacement | Key Verification |
| --- | --- | --- |
| FlashAttention 2 (Cross-Attn + 3D shifted-window varlen Self-Attn) | `mx.fast.scaled_dot_product_attention` with **D=96→128 zero-padding** (`scale=96**-0.5`, slice `:96`) + length-bucketed masked SDPA ([`metal_attention.py`](direct3d_mlx/kernels/metal_attention.py)) | Hits fused `steel_attention` FlashAttention: `L=32768` peak **17.43 GB → 0.60 GB** (**28.8×**), `N=49032` **1087.9 ms → 70.6 ms** (**15.4×**), `max_err=0.0117` (BF16) |
| `third_party/voxelization` (`cudavoxelize`) | Fused Metal SAT patch-space atomic bitset kernel ([`metal_voxel.py`](direct3d_mlx/kernels/metal_voxel.py)) | Avoids `dim³` bool buffer (**3.375 GiB** at `1536³`); **`0.065s` / `0.037 GB`** peak at `1536³` (`127,813` patches) |
| `third_party/fill_holes` (`fillhole_cpp`) | Multithreaded native macOS C++20 dylib ([`fill_holes_ext.cpp`](native/fill_holes_ext.cpp)) | Exact loop-building & ear-clipping port; capped `230/230` (`512³`) and `146/146` (`1024³`) loops |
| `third_party/texture_voxelization` (`surface_cover.cu`) | Multithreaded native macOS C++20 exact `double` Sutherland-Hodgman dylib ([`surface_cover_ext.cpp`](native/surface_cover_ext.cpp)) | `4,129,854` exact surface voxels on 2M-triangle armor in **`5.46s`** |
| `NVlabs/nvdiffrast` (`bake.py` UV rasterize) | Multithreaded native macOS C++20 top-left-rule double-precision barycentric rasterizer + overlap conflict check ([`uv_raster_ext.cpp`](native/uv_raster_ext.cpp)) | Full `xatlas` + raster + surface-aware interpolation + island padding + `2048²` GLB bake on 2M faces in **`23.39s`** |
| `DINOv3` / `DINOv2` / `SparseDiT` / `VecShape` | Pure MLX modules with 100% strict key/shape parity | DINOv3 vs PyTorch FP32 `cos = 0.99994–0.99998`; SparseDiT `664/664`; VecSetDiT `658/658`; VAE `326/326`; DINOv2 `438/438` |

---

## Verified M3 Max 128 GB Benchmarks

### End-to-End Runs (`6_normal.png` + `6.obj` + `6.png`)

| Stage / Pipeline | Time | MLX Infer Peak | RSS HWM | Output |
| --- | ---: | ---: | ---: | --- |
| **`512³` Geometry** (BF16, `--offload`, `11,758` patches, 15 steps, CFG 4.0) | **`103.51s`** | **`4.80 GB`** steady (`6.80 GB` FP32 load) | `12.71 GB` | `1,882,652` faces (`230/230` holes filled) |
| **`512³ → 1024³` Cascade** (BF16, `--offload`, `53,931` patches, 15 steps, CFG 4.0) | **`1,052.19s`** (17m33s) | **`8.26 GB`** | `13.62 GB` | `2,000,000` faces (`146/146` holes filled, 34 MB GLB) |
| **`tex_1024 + 2048²` UV Bake** (BF16, `53,942` patches, `4,129,854` voxels, 15 steps, CFG 2.0, `time_shift=2.0`) | **`969.93s`** (16m11s) | **`9.23 GB`** | `14.29 GB` | **63 MB** textured GLB (`1,183,371` verts / `2,000,000` faces) |
| **`VecShape` Coarse Stage** (FP16, `--offload`, 50 steps, 4,096 latents, 3.764B params) | **`575.85s`** (9m36s) | **`15.91 GB`** (`6.53 GB` VAE decode) | `30.56 GB` | `1,080,412` verts / `2,161,876` faces |

Breakdown highlights:
- `512³` BF16 offload: `voxelize 0.03s` + `dinov3 0.76s` + `dit 100.95s` + `sparse_mc 1.77s` (Q8 offload `dit 109.78s`; Q4 offload `dit 109.95s`; BF16 resident `dit 102.61s`, `8.48 GB` peak / `16.09 GB` RSS HWM).
- `1024³` cascade: `512³ 102.95s` + `voxelize_1024 0.07s` + `dinov3_1024 1.46s` + `dit_1024 930.11s` + `sparse_mc_1024 14.40s` (`7,481,412` raw faces) + `pyfqmr 3.20s` (`2,000,000` faces).
- `tex_1024`: `dinov3_tex_1024 1.46s` + `surface_cover_1024 5.46s` + `texture_dit_1024 939.62s` + `bake_uv_2048 23.39s`.
- `VecShape`: `vecshape_dinov2 3.68s` (`1.83 GB`) + `vecshape_dit 515.36s` (`9.44s/it`, `15.91 GB`) + `vecshape_vae_decode_mc 56.81s` (`64³→127³→253³→505³`, `6.53 GB`).

### Steady-State Memory & Quantization Matrix

Subprocess-isolated measurements (`mx.reset_peak_memory()` after load/quantize + `clear_cache()`):

| Stage | Tokens | BF16 wt / infer peak / 1-step | Q8 wt / infer peak / 1-step | Q4 wt / infer peak / 1-step |
| --- | ---: | ---: | ---: | ---: |
| `dinov3_512` | 1,029 | `1.68 / 2.36 GB / 0.22s` | `0.90 / 1.81 GB / 0.23s` | `0.48 / 1.41 GB / 0.22s` |
| `dinov3_1024` | 4,101 | `1.68 / 2.50 GB / 0.90s` | `0.90 / 1.91 GB / 1.05s` | `0.48 / 1.49 GB / 0.97s` |
| `dinov3_1536` | 9,221 | `1.68 / 2.69 GB / 2.66s` | `0.90 / 1.79 GB / 2.89s` | `0.48 / 1.37 GB / 2.88s` |
| `shape_512` | 11,758 | `3.04 / 4.80 GB / 7.63s` | `2.08 / 3.88 GB / 7.96s` | `1.56 / 3.37 GB / 7.58s` |
| `shape_1024` | 53,287 | `3.04 / 8.20 GB / 72.50s` | `2.08 / 7.24 GB / 76.73s` | `1.56 / 6.72 GB / 68.40s` |
| `tex_1024` | 53,287 | `3.15 / 8.77 GB / 76.51s` | `2.18 / 7.81 GB / 76.03s` | `1.67 / 7.29 GB / 72.79s` |
| `shape_1536` | 127,813 | `3.04 / 17.79 GB / 327.78s` | `2.08 / 16.83 GB / 331.63s` | `1.56 / 16.31 GB / 329.04s` |

> `dit_load_peak_gb` is `6.80–7.14 GB` when loading upstream FP32 safetensors directly; pre-converted BF16 weights cut download size and load peak down to match `weight_gb` (`3.04–3.15 GB`).

---

## Apple Silicon RAM Tier Recommendations (Chrome-Open Headroom)

Assumes typical desktop macOS + Chrome open alongside inference:

| Mac Unified RAM | Recommended Config | Practical Ceiling |
| --- | --- | --- |
| **16 GB** | `--offload --quant q4` (or BF16 up to `1024³` with pre-converted weights) | `512³` + `1024³` + `tex_1024` (`6.7–7.3 GB` steady peak); `1536³` requires lowering `--max-tokens` (e.g. `40k–60k`) |
| **24 GB** | `--offload` BF16 for `512³`/`1024³`/`tex_1024`; `--quant q4` for `1536³` | Full `512³` + `1024³` + `tex_1024` BF16; `1536³` tight in Q4 (`16.3 GB` steady peak) |
| **32–36 GB** | `--offload` BF16 for all stages | Full `512³` + `1024³` + `1536³` (`17.8 GB` steady peak) + `tex_1024` BF16 comfortably |
| **48–64 GB** | `--resident` BF16 (all 5 models `13.95 GB` weights + max `1536³` act `~14.75 GB` ≈ `28.7 GB`) | Full resident cascade incl. `1536³` + `VecShape` (`~8.7 GB` BF16 weights) |
| **128 GB** | `--resident` BF16 | Effortless full resident pipeline + concurrent Blender/rendering |

---

## Honest Limitations & Provenance

- **Generation speed:** On M3 Max, `1024³` geometry + `2K` albedo texture takes **~34 min** total (`17m33s` geometry + `16m11s` texture). Full `1536³` (`127,813` tokens, 15 steps, `cfg_interval=[0.1, 0.9]`, ~12 CFG + 3 single steps) is estimated at **~74 min**. This port prioritizes exact fidelity, zero CUDA, and low memory peak over interactive speed.
- **Stage verification scope:** `VecShape` and `Direct3D-V3` stages were verified end-to-end separately; upstream pre-generated normal maps (`tests_assets/*_normal.png`) were used for `Direct3D-V3` geometry conditioning instead of running `Qwen-Image-2.1-Turbo`.
- **DINOv3 mirror provenance:** Official `facebook/dinov3-vith16plus-pretrain-lvd1689m` is gated (`403 GatedRepoError`). `scripts/download_models.py` pulls from the public non-gated mirror `visualbruno/dinov3-vith16plus-pretrain-lvd1689m` (identical LFS SHA-256 `3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d`, retains Meta's `LICENSE`). Meta-gated `dinov3-vith16plus` weights are **never** redistributed in this repository or our Hugging Face weight repo.
- **Weight files:** Pre-converted compact BF16 MIT weights are intended for `Direct3D-V3-1.1` only (`shape_transformers_{512,1024,1536}` and `texture_transformers_1024`). External backbones (`dinov3`, `dinov2`, `BiRefNet`, `VecShape`) retain their respective upstream licenses.
- **License note on `tests_assets`:** Sample PNG/WebP images are from upstream MIT `DreamTechAI/Direct3D-V3`; large `.obj` coarse meshes are excluded from git via `.gitignore`.

---

## Citation

If you use this work, please cite the original **Direct3D-V3** paper (ACM Transactions on Graphics, SIGGRAPH Asia 2026):

```bibtex
@article{wu2026direct3dv3,
  title   = {{Direct3D-V3}: Latent-Free Diffusion Transformers in the Native Voxel Domain},
  author  = {Wu, Shuang and Qian, Jiachen and Lin, Youtian and Zhang, Feihu and
             Torr, Philip and Yao, Yao and Cao, Xun},
  journal = {ACM Transactions on Graphics},
  year    = {2026},
  volume  = {45},
  number  = {6},
  articleno = {244},
  doi     = {10.1145/3842524}
}
```

Upstream repositories:
- [DreamTechAI/Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) (MIT)
- [DreamTechAI/VecShape](https://github.com/DreamTechAI/VecShape) (MIT)
- Paper: [DOI 10.1145/3842524](https://dl.acm.org/doi/10.1145/3842524) · [arXiv:2611.26511](https://arxiv.org/abs/2611.26511)

## License

Released under the [MIT License](LICENSE), preserving upstream copyright attribution to `Direct3D-V3` and `VecShape` contributors. External model weights retain their respective licenses.
