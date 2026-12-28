"""End-to-end Pure MLX pipelines for Direct3D-V3 (v1.1 + texture_1024) and VecShape."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import trimesh
from PIL import Image

from .config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TARGET_FACES,
    RESOLUTIONS,
    TEXTURE_RESOLUTIONS,
    resolve_component_dir,
    resolve_models_root,
)
from .kernels.metal_voxel import mesh_patches_mlx
from .memory import MemoryProfiler, clear_mlx_memory, quantize_linear_layers
from .models.dinov2 import DINOv2FeatureExtractorMLX
from .models.dinov3 import DINOv3FeatureExtractorMLX
from .models.sparse_dit import SparseDiTMLX
from .models.vecshape import ShapeVAEDecoderMLX, SurfaceGridMLX, VecSetDiTMLX
from .schedulers.samplers import sample_albedo, sample_velocity, sample_x0
from .utils.bake import bake_texture_cpu
from .utils.image import prepare_image, prepare_texture_image, prepare_vecshape_image
from .utils.mesh_io import export_mesh, export_voxel_cubes_ply, load_coarse
from .utils.sparse_mc import sparse_mc_infer
from .utils.surface import SurfaceCPU


def _dtype_from_name(name: str) -> mx.Dtype:
    m = {"bfloat16": mx.bfloat16, "bf16": mx.bfloat16, "float16": mx.float16, "fp16": mx.float16, "float32": mx.float32}
    k = name.lower()
    if k not in m:
        raise ValueError(f"Unsupported dtype {name!r}")
    return m[k]


class VecShapeMLXPipeline:
    """Pure MLX port of VecShape Stage 1 coarse mesh generator."""

    def __init__(
        self,
        models_root: str | Path | None = None,
        *,
        dtype: str = "float16",
        quant: str = "none",
        offload: bool = True,
    ):
        self.models_root = resolve_models_root(models_root)
        self.vec_dir = resolve_component_dir(self.models_root, "VecShape")
        self.dinov2_dir = resolve_component_dir(self.models_root, "dinov2-large")
        self.dtype = _dtype_from_name(dtype)
        self.quant = quant
        self.offload = offload
        self.index = json.loads((self.vec_dir / "model_index.json").read_text(encoding="utf-8"))
        self._encoder: DINOv2FeatureExtractorMLX | None = None
        self._dit: VecSetDiTMLX | None = None
        self._decoder: ShapeVAEDecoderMLX | None = None

    def _get_encoder(self) -> DINOv2FeatureExtractorMLX:
        if self._encoder is None:
            enc = DINOv2FeatureExtractorMLX.from_pretrained(
                self.dinov2_dir, image_size=self.index["conditioning"]["image_size"], dtype=self.dtype
            )
            self._encoder = quantize_linear_layers(enc, self.quant)
        return self._encoder

    def _get_dit(self) -> VecSetDiTMLX:
        if self._dit is None:
            cfg = json.loads((self.vec_dir / self.index["dit"] / "config.json").read_text(encoding="utf-8"))
            dit = VecSetDiTMLX.from_safetensors(self.vec_dir / self.index["dit"] / "model.safetensors", cfg, dtype=self.dtype)
            self._dit = quantize_linear_layers(dit, self.quant)
        return self._dit

    def _get_decoder(self) -> ShapeVAEDecoderMLX:
        if self._decoder is None:
            cfg = json.loads((self.vec_dir / self.index["vae_decoder"] / "config.json").read_text(encoding="utf-8"))
            dec = ShapeVAEDecoderMLX.from_safetensors(
                self.vec_dir / self.index["vae_decoder"] / "model.safetensors", cfg["architecture"], dtype=self.dtype
            )
            self._decoder = quantize_linear_layers(dec, self.quant)
        return self._decoder

    def release(self) -> None:
        self._encoder = None
        self._dit = None
        self._decoder = None
        clear_mlx_memory()

    def __call__(
        self,
        image: Image.Image | str | Path,
        *,
        num_latents: int | None = None,
        steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int = 2026,
        remove_background=None,
        profiler: MemoryProfiler | None = None,
    ) -> trimesh.Trimesh:
        prof = profiler or MemoryProfiler()
        samp = self.index["sampling"]
        n_lat = num_latents or samp["num_latents"]
        n_steps = steps or samp["steps"]
        cfg_s = samp["guidance_scale"] if guidance_scale is None else guidance_scale
        vae_cfg = json.loads((self.vec_dir / self.index["vae_decoder"] / "config.json").read_text(encoding="utf-8"))

        pixels = prepare_vecshape_image(image, remove_background=remove_background)
        with prof.stage("vecshape_dinov2"):
            enc = self._get_encoder()
            cond = enc(pixels)
            if self.offload:
                self._encoder = None
                del enc
                clear_mlx_memory()

        with prof.stage("vecshape_dit") as ex:
            ex["steps"] = n_steps
            ex["num_latents"] = n_lat
            dit = self._get_dit()
            key = mx.random.key(seed)
            latents = mx.random.normal((1, n_lat, dit.latent_dim), dtype=mx.float32, key=key)
            latents = sample_velocity(
                dit, latents, cond, steps=n_steps, guidance_scale=cfg_s, training_timesteps=samp["training_timesteps"]
            )
            del cond
            if self.offload:
                self._dit = None
                del dit
                clear_mlx_memory()

        with prof.stage("vecshape_vae_decode_mc") as ex:
            dec = self._get_decoder()
            scaled = (1.0 / vae_cfg["latent_scale"]) * latents + vae_cfg["latent_shift"]
            feats = dec(scaled)
            grid = SurfaceGridMLX(**vae_cfg["mesh"])
            vol = grid.sample(dec.field, feats)
            verts, faces = grid.extract(vol)
            ex["faces"] = int(len(faces))
            del feats, vol
            if self.offload:
                self._decoder = None
                del dec
                clear_mlx_memory()

        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


class Direct3DV3MLXPipeline:
    """Pure MLX port of Direct3D-V3 (v1.1 + 1024 Albedo Texture) with staged offload & quantization."""

    def __init__(
        self,
        models_root: str | Path | None = None,
        *,
        dtype: str = "bfloat16",
        quant: str = "none",
        offload: bool = True,
        use_metal_attn: bool = True,
        group_size: int = 64,
    ):
        self.models_root = resolve_models_root(models_root)
        self.d3d_dir = resolve_component_dir(self.models_root, "Direct3D-V3-1.1")
        self.dinov3_dir = resolve_component_dir(self.models_root, "dinov3-vith16plus")
        self.index = json.loads((self.d3d_dir / "model_index.json").read_text(encoding="utf-8"))
        self.dtype = _dtype_from_name(dtype)
        self.quant = quant
        self.group_size = group_size
        self.offload = offload
        self.use_metal_attn = use_metal_attn

        self._encoder: DINOv3FeatureExtractorMLX | None = None
        self._stages: dict[int, tuple[dict, SparseDiTMLX]] = {}
        self._tex_stage: tuple[dict, SparseDiTMLX] | None = None

    def _stage_cfg(self, resolution: int, texture: bool = False) -> tuple[dict, Path]:
        prefix = "texture_transformers" if texture else "shape_transformers"
        folder = self.index[f"{prefix}_{resolution}"]
        cfg_path = self.d3d_dir / folder / "config.json"
        w_path = self.d3d_dir / folder / "model.safetensors"
        return json.loads(cfg_path.read_text(encoding="utf-8")), w_path

    def _get_encoder(self) -> DINOv3FeatureExtractorMLX:
        if self._encoder is None:
            enc = DINOv3FeatureExtractorMLX.from_pretrained(self.dinov3_dir, dtype=self.dtype)
            self._encoder = quantize_linear_layers(enc, self.quant, group_size=self.group_size)
            mx.eval(self._encoder.parameters())
        return self._encoder

    def _get_shape_stage(self, resolution: int) -> tuple[dict, SparseDiTMLX]:
        if resolution not in self._stages:
            cfg, w_path = self._stage_cfg(resolution, texture=False)
            model = SparseDiTMLX.from_safetensors(w_path, cfg["denoiser"], dtype=self.dtype, use_metal=self.use_metal_attn)
            quantize_linear_layers(model, self.quant, group_size=self.group_size)
            mx.eval(model.parameters())
            self._stages[resolution] = (cfg, model)
        return self._stages[resolution]

    def _get_texture_stage(self, resolution: int = 1024) -> tuple[dict, SparseDiTMLX]:
        if self._tex_stage is None:
            cfg, w_path = self._stage_cfg(resolution, texture=True)
            model = SparseDiTMLX.from_safetensors(w_path, cfg["denoiser"], dtype=self.dtype, use_metal=self.use_metal_attn)
            quantize_linear_layers(model, self.quant, group_size=self.group_size)
            mx.eval(model.parameters())
            self._tex_stage = (cfg, model)
        return self._tex_stage

    def release_all(self) -> None:
        self._encoder = None
        self._stages.clear()
        self._tex_stage = None
        clear_mlx_memory()

    def _encode_image(self, pixels_chw: np.ndarray, image_size: int, profiler: MemoryProfiler, label: str) -> mx.array:
        with profiler.stage(label) as ex:
            ex["image_size"] = image_size
            enc = self._get_encoder()
            from mlx.utils import tree_flatten
            ex["weight_gb"] = round(sum(v.nbytes for _, v in tree_flatten(enc.parameters())) / 1e9, 3)
            clear_mlx_memory()
            mx.reset_peak_memory()
            cond = enc(pixels_chw, image_size)
            ex["infer_peak_gb"] = round(mx.get_peak_memory() / 1e9, 3)
            ex["cond_shape"] = list(cond.shape)
            if self.offload:
                self._encoder = None
                del enc
                clear_mlx_memory()
        return cond

    def __call__(
        self,
        image: Image.Image | str | Path,
        coarse_mesh: trimesh.Trimesh | str | Path,
        *,
        resolution: int = 1024,
        steps_override: dict[int, int] | None = None,
        cfg_override: dict[int, float] | None = None,
        time_shift: float = 1.0,
        generate_texture: bool = False,
        texture_image: Image.Image | str | Path | None = None,
        texture_resolution: int = 1024,
        texture_size: int = 2048,
        texture_steps: int | None = None,
        texture_cfg: float | None = None,
        texture_time_shift: float = 2.0,
        seed: int = 2026,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        mc_threshold: float | None = None,
        target_faces: int | None = DEFAULT_TARGET_FACES,
        fill_holes: bool = True,
        save_intermediates_dir: Path | None = None,
        remove_background=None,
    ) -> tuple[trimesh.Trimesh, dict]:
        if resolution not in RESOLUTIONS:
            raise ValueError(f"resolution must be in {RESOLUTIONS}")
        prof = MemoryProfiler()
        steps_map = steps_override or {}
        cfg_map = cfg_override or {}

        mesh = load_coarse(coarse_mesh)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        pixels = prepare_image(image, remove_background=remove_background, size=1536)

        if save_intermediates_dir is not None:
            save_intermediates_dir.mkdir(parents=True, exist_ok=True)
            mesh.export(save_intermediates_dir / "stage0_coarse.glb")

        for stage in RESOLUTIONS:
            if stage > resolution:
                break
            cfg_meta, _ = self._stage_cfg(stage, texture=False)
            p_size = cfg_meta["denoiser"]["patch_size"]
            with prof.stage(f"voxelize_{stage}") as ex:
                coords_np = mesh_patches_mlx(verts, faces, stage, p_size, max_tokens)
                ex["tokens"] = int(len(coords_np))
                if save_intermediates_dir is not None:
                    export_voxel_cubes_ply(coords_np[:, 1:], stage // p_size, save_intermediates_dir / f"voxels_patch_{stage}.ply")

            cond = self._encode_image(pixels, cfg_meta["image_size"], prof, f"dinov3_encode_{stage}")

            samp = cfg_meta["sampling"].copy()
            s_steps = steps_map.get(stage, samp["steps"])
            s_cfg = cfg_map.get(stage, samp["guidance_scale"])
            with prof.stage(f"shape_dit_{stage}") as ex:
                ex["steps"] = s_steps
                ex["cfg"] = s_cfg
                ex["tokens"] = int(len(coords_np))
                ex["quant"] = self.quant
                _, model = self._get_shape_stage(stage)
                from mlx.utils import tree_flatten
                ex["weight_gb"] = round(sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e9, 3)
                clear_mlx_memory()
                mx.reset_peak_memory()
                sdf = sample_x0(
                    model,
                    coords_np,
                    cond,
                    patch_size=p_size,
                    steps=s_steps,
                    guidance_scale=s_cfg,
                    cfg_interval=tuple(samp["cfg_interval"]),
                    seed=seed,
                    resolution=stage,
                    clamp_range=tuple(samp["clamp_range"]),
                    time_shift=time_shift,
                )
                ex["infer_peak_gb"] = round(mx.get_peak_memory() / 1e9, 3)
                sdf_np = np.array(sdf, dtype=np.float32)
                del cond, sdf
                if self.offload:
                    self._stages.pop(stage, None)
                    del model
                    clear_mlx_memory()

            thr = cfg_meta["mc_threshold"] if mc_threshold is None else mc_threshold
            with prof.stage(f"sparse_mc_{stage}") as ex:
                verts, faces = sparse_mc_infer(sdf_np, coords_np[:, 1:], stage, p_size, thr, fill_holes=fill_holes)
                ex["verts"] = int(len(verts))
                ex["faces"] = int(len(faces))
                if save_intermediates_dir is not None:
                    stage_mesh = export_mesh(verts, faces, target_faces)
                    stage_mesh.export(save_intermediates_dir / f"shape_{stage}.glb")

        with prof.stage("simplify_export") as ex:
            final_mesh = export_mesh(verts, faces, target_faces)
            ex["final_verts"] = int(len(final_mesh.vertices))
            ex["final_faces"] = int(len(final_mesh.faces))

        if generate_texture:
            tex_src = texture_image if texture_image is not None else image
            final_mesh = self.texture_mesh(
                tex_src,
                final_mesh,
                texture_resolution=texture_resolution,
                texture_size=texture_size,
                steps=texture_steps,
                guidance_scale=texture_cfg,
                time_shift=texture_time_shift,
                seed=seed,
                profiler=prof,
                save_intermediates_dir=save_intermediates_dir,
                remove_background=remove_background,
            )

        return final_mesh, prof.summary()

    def texture_mesh(
        self,
        image: Image.Image | str | Path,
        mesh: trimesh.Trimesh | str | Path,
        *,
        texture_resolution: int = 1024,
        texture_size: int = 2048,
        steps: int | None = None,
        guidance_scale: float | None = None,
        time_shift: float = 2.0,
        seed: int = 2026,
        profiler: MemoryProfiler | None = None,
        save_intermediates_dir: Path | None = None,
        remove_background=None,
    ) -> trimesh.Trimesh:
        if texture_resolution not in TEXTURE_RESOLUTIONS:
            raise ValueError(f"Unsupported texture_resolution {texture_resolution}")
        prof = profiler or MemoryProfiler()
        mesh_obj = load_coarse(mesh)
        cfg_meta, _ = self._stage_cfg(texture_resolution, texture=True)
        pixels = prepare_texture_image(image, cfg_meta["image_size"], remove_background=remove_background)
        cond = self._encode_image(pixels, cfg_meta["image_size"], prof, f"dinov3_encode_tex_{texture_resolution}")

        with prof.stage(f"texture_surface_cover_{texture_resolution}") as ex:
            surface = SurfaceCPU(mesh_obj, resolution=texture_resolution)
            ex["surface_voxels"] = int(len(surface.coords))

        samp = cfg_meta["sampling"]
        t_steps = samp["steps"] if steps is None else steps
        t_cfg = samp["guidance_scale"] if guidance_scale is None else guidance_scale
        with prof.stage(f"texture_dit_{texture_resolution}") as ex:
            ex["steps"] = t_steps
            ex["cfg"] = t_cfg
            ex["quant"] = self.quant
            _, model = self._get_texture_stage(texture_resolution)
            from mlx.utils import tree_flatten
            ex["weight_gb"] = round(sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e9, 3)
            clear_mlx_memory()
            mx.reset_peak_memory()
            colors = sample_albedo(
                model,
                surface.coords,
                cond,
                resolution=texture_resolution,
                patch_size=cfg_meta["denoiser"]["patch_size"],
                steps=t_steps,
                guidance_scale=t_cfg,
                cfg_interval=tuple(samp["cfg_interval"]),
                time_shift=time_shift,
                seed=seed,
            )
            ex["infer_peak_gb"] = round(mx.get_peak_memory() / 1e9, 3)
            del cond
            if self.offload:
                self._tex_stage = None
                del model
                clear_mlx_memory()

        if save_intermediates_dir is not None:
            export_voxel_cubes_ply(
                surface.coords, texture_resolution, save_intermediates_dir / f"voxels_albedo_{texture_resolution}.ply", colors=colors
            )

        with prof.stage(f"bake_uv_{texture_size}") as ex:
            textured = bake_texture_cpu(surface, colors, size=texture_size)
            ex["textured_faces"] = int(len(textured.faces))
            if save_intermediates_dir is not None:
                textured.export(save_intermediates_dir / f"textured_{texture_resolution}.glb")
        return textured
