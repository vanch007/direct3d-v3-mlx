"""Diffusion / flow-matching samplers for Direct3D-V3 and VecShape (Pure MLX)."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
from tqdm import trange

from ..models.sparse_dit import SparseDiTMLX
from ..models.vecshape import VecSetDiTMLX


def _flow_timesteps(steps: int, time_shift: float) -> np.ndarray:
    if not math.isfinite(time_shift) or time_shift <= 0:
        raise ValueError("time_shift must be finite and positive.")
    times = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
    if time_shift == 1.0:
        return times
    factor = 1.0 / time_shift
    times = factor * times / (1.0 + (factor - 1.0) * times)
    times[-1] = 1.0
    if not np.all(times[1:] > times[:-1]):
        raise ValueError("time_shift must produce strictly increasing timesteps.")
    return times


def sample_x0(
    model: SparseDiTMLX,
    coords_np: np.ndarray,
    cond: mx.array,
    *,
    patch_size: int,
    steps: int,
    guidance_scale: float,
    cfg_interval: tuple[float, float],
    seed: int = 2026,
    resolution: int | None = None,
    clamp_range: tuple[float, float] = (-1.0, 1.0),
    time_shift: float = 1.0,
    occupied_mask: mx.array | None = None,
    on_sampling_step=None,
) -> mx.array:
    """Pure MLX port of upstream Direct3D-V3 x0 prediction flow sampler."""
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer.")
    cmin, cmax = clamp_range
    num_patches = len(coords_np)
    p3 = patch_size**3
    shape = (num_patches, p3 * model.out_channels)
    rope_cos_sin, window_cache = model.prepare_geometry_cache(coords_np)

    rng_key = mx.random.key(seed)
    rng_key, k_init = mx.random.split(rng_key)
    latents = mx.random.normal(shape, dtype=mx.float32, key=k_init)
    missing = None
    if occupied_mask is not None:
        missing = ~occupied_mask[..., None]  # (N, p3, 1)
        latents = mx.where(missing, 0.0, latents.reshape(num_patches, p3, -1)).reshape(shape)
    mx.eval(latents)

    times = _flow_timesteps(steps, time_shift)
    low, high = cfg_interval
    guided = [(times[i] < high) and (low == 0.0 or times[i] > low) for i in range(steps)]
    sdf = occupied_mask is None
    uncond = mx.zeros_like(cond) if guidance_scale > 1.0 else None

    label = "Sampling" if sdf else "Albedo"
    if resolution is not None:
        label += f" {resolution}³"

    for i in trange(steps, desc=f"{label} shape={shape}"):
        t = mx.array([float(times[i])], dtype=mx.float32)
        pred = model(latents, t, cond, rope_cos_sin, window_cache).reshape(shape).astype(mx.float32)
        if uncond is not None and guided[i]:
            null = model(latents, t, uncond, rope_cos_sin, window_cache).reshape(shape).astype(mx.float32)
            pred = null + float(guidance_scale) * (pred - null)
        latents = mx.clip(pred, cmin, cmax)
        if sdf or i + 1 < steps:
            t_next = float(times[i + 1])
            rng_key, k_step = mx.random.split(rng_key)
            noise = mx.random.normal(shape, dtype=mx.float32, key=k_step)
            latents = latents * t_next + (1.0 - t_next) * noise
        if missing is not None:
            latents = mx.where(missing, 0.0, latents.reshape(num_patches, p3, -1)).reshape(shape)
        mx.eval(latents)
        if on_sampling_step is not None:
            on_sampling_step(resolution, i + 1, steps)
    return latents


def sample_albedo(
    model: SparseDiTMLX,
    voxel_coords_np: np.ndarray,
    cond: mx.array,
    *,
    resolution: int,
    patch_size: int,
    steps: int = 15,
    guidance_scale: float = 2.0,
    cfg_interval: tuple[float, float] = (0.1, 0.9),
    time_shift: float = 2.0,
    seed: int = 2026,
    on_sampling_step=None,
) -> np.ndarray:
    """Pack sparse surface voxels into 8³ patches, run Albedo DiT, and return RGB in [0, 1]."""
    p = patch_size
    if resolution % p != 0:
        raise ValueError("Texture patch_size must divide voxel resolution.")
    width = resolution // p
    coords = voxel_coords_np.astype(np.int64)
    bx, by, bz = coords[:, 0] // p, coords[:, 1] // p, coords[:, 2] // p
    patch_keys = (bx * width + by) * width + bz
    unique_keys, block_inv = np.unique(patch_keys, return_inverse=True)
    patch_coords = np.zeros((len(unique_keys), 4), dtype=np.int32)
    patch_coords[:, 1] = unique_keys // (width * width)
    patch_coords[:, 2] = (unique_keys // width) % width
    patch_coords[:, 3] = unique_keys % width

    lx, ly, lz = coords[:, 0] % p, coords[:, 1] % p, coords[:, 2] % p
    slots = (lx * p + ly) * p + lz
    occupied_np = np.zeros((len(unique_keys), p**3), dtype=bool)
    occupied_np[block_inv, slots] = True

    latents = sample_x0(
        model,
        patch_coords,
        cond,
        patch_size=p,
        steps=steps,
        guidance_scale=guidance_scale,
        cfg_interval=cfg_interval,
        seed=seed,
        resolution=resolution,
        time_shift=time_shift,
        occupied_mask=mx.array(occupied_np),
        on_sampling_step=on_sampling_step,
    )
    lat_np = np.array(latents, dtype=np.float32).reshape(len(unique_keys), p**3, 3)
    colors = lat_np[block_inv, slots]
    if not np.isfinite(colors).all():
        raise FloatingPointError("Non-finite albedo prediction.")
    return np.clip((colors + 1.0) * 0.5, 0.0, 1.0)


def sample_velocity(
    model: VecSetDiTMLX,
    latents: mx.array,
    cond: mx.array,
    *,
    steps: int = 50,
    guidance_scale: float = 5.0,
    training_timesteps: float = 1000.0,
) -> mx.array:
    """Euler velocity sampler matching upstream VecShape."""
    sigmas = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    delta_sigmas = np.concatenate([sigmas[1:], np.ones((1,), dtype=np.float32)]) - sigmas
    use_cfg = guidance_scale > 0.0
    if not use_cfg:
        cond = cond[:1]
    for i in trange(steps, desc="Sampling VecShape"):
        dt = float(delta_sigmas[i])
        t_val = float(sigmas[i])
        inp = mx.concatenate([latents, latents], axis=0) if use_cfg else latents
        ts = mx.full((inp.shape[0],), t_val, dtype=mx.float32)
        vel = model(inp, ts, cond).astype(mx.float32)
        if use_cfg:
            v_cond, v_uncond = mx.split(vel, 2, axis=0)
            vel = v_uncond + float(guidance_scale) * (v_cond - v_uncond)
        latents = latents + dt * vel
        mx.eval(latents)
    return latents
