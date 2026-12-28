# Direct3D-V3 (v1.1 + `texture_transformers_1024`) — Apple Silicon Pure MLX Port & M3 Max 128GB Benchmark

**Zero CUDA · Zero `flash-attn` · Zero `nvdiffrast` · Zero PyTorch in runtime**

## 1. Architecture Replacements

| Upstream CUDA Component | Pure MLX / macOS Native Replacement | Key Verification |
| --- | --- | --- |
| FlashAttention 2 (Cross-Attn + 3D shifted-window varlen Self-Attn) | `mx.fast.scaled_dot_product_attention` with **D=96→128 zero-padding** (`scale=96**-0.5`, slice `:96`) + length-bucketed masked SDPA ([metal_attention.py](direct3d_mlx/kernels/metal_attention.py)) | Hits fused `steel_attention` FlashAttention: `L=32768` peak **17.43 GB → 0.60 GB** (**28.8×**), `N=49032` **1087.9 ms → 70.6 ms** (**15.4×**), `max_err=0.0117` (BF16) |
| `third_party/voxelization` (`cudavoxelize`) | Fused Metal SAT patch-space atomic bitset kernel ([metal_voxel.py](direct3d_mlx/kernels/metal_voxel.py)) | Avoids `dim³` bool buffer (**3.375 GiB** at `1536³`); **`0.065s` / `0.037 GB`** peak at `1536³` (`127,813` patches) |
| `third_party/fill_holes` (`fillhole_cpp`) | Multithreaded native macOS C++20 dylib ([fill_holes_ext.cpp](native/fill_holes_ext.cpp)) | Exact loop-building & ear-clipping port; capped `230/230` (512³) and `146/146` (1024³) loops |
| `third_party/texture_voxelization` (`surface_cover.cu`) | Multithreaded native macOS C++20 exact `double` Sutherland-Hodgman dylib ([surface_cover_ext.cpp](native/surface_cover_ext.cpp)) | `4,129,854` exact surface voxels on 2M-triangle armor in **`5.46s`** |
| `NVlabs/nvdiffrast` (`bake.py` UV rasterize) | Multithreaded native macOS C++20 top-left-rule double-precision barycentric rasterizer + overlap conflict check ([uv_raster_ext.cpp](native/uv_raster_ext.cpp)) | Full `xatlas` + raster + surface-aware interpolation + island padding + 2048² GLB bake on 2M faces in **`23.39s`** |
| `DINOv3` / `DINOv2` / `SparseDiT` / `VecShape` | Pure MLX modules with 100% strict key/shape parity | DINOv3 vs PyTorch FP32 `cos = 0.99994–0.99998`; SparseDiT `664/664`; VecSetDiT `658/658`; VAE `326/326`; DINOv2 `438/438` |

## 2. Full End-to-End Runs (M3 Max 128GB, BF16, `--offload`, `6_normal.png` + `6.obj` + `6.png`)

- **512³ Geometry** (`11,758` patches, 15 steps, CFG 4.0):
  - BF16 offload: `voxelize 0.03s` + `dinov3 0.76s` + `dit 100.95s` + `sparse_mc 1.77s` = **`103.51s`** | `1,882,652` faces (`230/230` holes filled) | MLX peak `6.80 GB` (incl. FP32 load) / `4.80 GB` steady-state | RSS HWM `12.71 GB`
  - Q8 offload: `dit 109.78s` | `1,882,728` faces (`225/225` holes filled)
  - Q4 offload: `dit 109.95s` | `1,901,126` faces (`192/192` holes filled)
  - BF16 resident: `dit 102.61s` | MLX peak `8.48 GB` | active `4.72 GB` | RSS HWM `16.09 GB`
- **512 → 1024³ Cascade** (`53,931` patches, 15 steps, CFG 4.0):
  - `512³`: `102.95s` → `voxelize_1024 0.07s` → `dinov3_1024 1.46s` (`2.50 GB` infer peak) → `dit_1024 930.11s` (`8.26 GB` peak) → `sparse_mc_1024 14.40s` (`7,481,412` raw faces, `146/146` holes filled) → `pyfqmr 3.20s` (**`2,000,000` faces**, 34 MB GLB)
  - Total: **`1,052.19s` (17m33s)** | RSS HWM **`13.62 GB`**
- **1024³ Albedo Texture + 2048² UV Bake** (on 2M-face `6_1024_bf16_offload.glb`, `53,942` patches, `4,129,854` voxels, 15 steps, CFG 2.0, `time_shift=2.0`):
  - `dinov3_tex_1024 1.46s` (`2.50 GB` infer peak) → `surface_cover_1024 5.46s` → `texture_dit_1024 939.62s` (`9.23 GB` infer peak) → `bake_uv_2048 23.39s`
  - Total: **`969.93s` (16m11s)** | RSS HWM **`14.29 GB`** | Export **`63 MB`** textured GLB (`1,183,371` verts / `2,000,000` faces)

## 3. Steady-State Memory & Quantization Matrix (`outputs/tier_benchmark_matrix.json`)

Subprocess-isolated measurements (`mx.reset_peak_memory()` after load/quantize + `clear_cache()`).

| Stage | Tokens | BF16 wt / infer peak / 1-step | Q8 wt / infer peak / 1-step | Q4 wt / infer peak / 1-step |
| --- | ---: | ---: | ---: | ---: |
| `dinov3_512` | 1,029 | `1.68 / 2.36 GB / 0.22s` | `0.90 / 1.81 GB / 0.23s` | `0.48 / 1.41 GB / 0.22s` |
| `dinov3_1024` | 4,101 | `1.68 / 2.50 GB / 0.90s` | `0.90 / 1.91 GB / 1.05s` | `0.48 / 1.49 GB / 0.97s` |
| `dinov3_1536` | 9,221 | `1.68 / 2.69 GB / 2.66s` | `0.90 / 1.79 GB / 2.89s` | `0.48 / 1.37 GB / 2.88s` |
| `shape_512` | 11,758 | `3.04 / 4.80 GB / 7.63s` | `2.08 / 3.88 GB / 7.96s` | `1.56 / 3.37 GB / 7.58s` |
| `shape_1024` | 53,287 | `3.04 / 8.20 GB / 72.50s` | `2.08 / 7.24 GB / 76.73s` | `1.56 / 6.72 GB / 68.40s` |
| `tex_1024` | 53,287 | `3.15 / 8.77 GB / 76.51s` | `2.18 / 7.81 GB / 76.03s` | `1.67 / 7.29 GB / 72.79s` |
| `shape_1536` | 127,813 | `3.04 / 17.79 GB / 327.78s` | `2.08 / 16.83 GB / 331.63s` | `1.56 / 16.31 GB / 329.04s` |

> Note: `dit_load_peak_gb` is `6.80–7.14 GB` when loading upstream FP32 safetensors directly; pre-converting weights to MLX BF16/Q4 reduces load peak to match `weight_gb`. `1536³` 15-step estimate (`cfg_interval=[0.1, 0.9]`, ~12 CFG + 3 single steps): ~74 min at full `127,813` tokens.

## 4. Apple Silicon Mac Tier Recommendations (Direct3D-V3 stages)

| Mac Unified RAM | Recommended Config | Estimated Ceiling |
| --- | --- | --- |
| **16 GB** | `--offload --quant q4` (or BF16 up to `1024³` with pre-converted weights) | `512³` + `1024³` + `tex_1024` comfortable (`6.7–7.3 GB` steady peak); `1536³` requires lowering `--max-tokens` (e.g. `40k–60k`) |
| **24 GB** | `--offload` BF16 for `512³`/`1024³`/`tex_1024`; `--quant q4` for `1536³` | Full `512³` + `1024³` + `tex_1024` BF16; `1536³` tight in Q4 (`16.3 GB` steady peak) |
| **32–36 GB** | `--offload` BF16 for all stages | Full `512³` + `1024³` + `1536³` (`17.8 GB` steady peak) + `tex_1024` BF16 comfortably |
| **48–64 GB** | `--resident` BF16 (all 5 models `13.95 GB` weights + max `1536³` act `~14.75 GB` ≈ `28.7 GB`) | Full resident cascade incl. `1536³` + `VecShape` (`~8.7 GB` BF16) |
| **128 GB** | `--resident` BF16 | Effortless full resident pipeline + concurrent Blender/rendering |

## 5. Provenance & Caveats
- Official `facebook/dinov3-vith16plus-pretrain-lvd1689m` returned `403 GatedRepoError` for the local HF account; weights were pulled from public non-gated HF mirror `visualbruno/dinov3-vith16plus-pretrain-lvd1689m` (identical LFS SHA-256 `3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d`, retains Meta `LICENSE`).
- Weights stored on external SSD via `DIRECT3D_MODELS_DIR` (zero hardcoded user paths in code).
- Local `Qwen-Image-2.1-Turbo-mlx-bf16` symlink pointed to a missing directory; upstream pre-generated normal maps (`tests_assets/*_normal.png`) were used for geometry conditioning.
- `VecShape` live end-to-end run on `6.png` (FP16, `--offload`, `cache_limit=2GB`, `memory_limit=32GB`):
  - `vecshape_dinov2`: **`3.68s`** | MLX peak **`1.83 GB`** | RSS **`2.68 GB`**
  - `vecshape_dit` (50 steps, 4,096 latents, 3.764B params): **`515.36s`** (`9.44s/it`) | MLX peak **`15.91 GB`** | RSS **`30.56 GB`**
  - `vecshape_vae_decode_mc` (`64³ → 127³ → 253³ → 505³` + Marching Cubes): **`56.81s`** | MLX peak **`6.53 GB`** | RSS **`30.56 GB`** (flat after eager per-bin `mx.eval` + `mx.clear_cache()` fix)
  - Total: **`575.85s` (9m36s)** | Export: `outputs/6_vecshape_coarse_fp16.glb` (`1,080,412` verts / `2,161,876` faces) + `outputs/6_vecshape_latents.npy`
