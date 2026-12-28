"""Pure MLX DINOv3 ViT-H+/16 feature extractor extracting layers (4, 8, 16, 32)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image
from safetensors import safe_open

DINO_FEATURE_LAYERS = (4, 8, 16, 32)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rope(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array, num_prefix: int) -> tuple[mx.array, mx.array]:
    # q, k: (B, H, N, D); cos, sin: (1, 1, N_patch, D)
    q_prefix, q_patch = q[:, :, :num_prefix, :], q[:, :, num_prefix:, :]
    k_prefix, k_patch = k[:, :, :num_prefix, :], k[:, :, num_prefix:, :]
    q_rot = q_patch * cos + _rotate_half(q_patch) * sin
    k_rot = k_patch * cos + _rotate_half(k_patch) * sin
    return mx.concatenate([q_prefix, q_rot], axis=2), mx.concatenate([k_prefix, k_rot], axis=2)


class DINOv3RoPEEmbedding:
    """2D axial RoPE matching HuggingFace DINOv3ViTRopePositionEmbedding (inference mode)."""

    def __init__(self, hidden_size: int, num_heads: int, patch_size: int, rope_theta: float = 100.0):
        self.patch_size = patch_size
        self.head_dim = hidden_size // num_heads
        self.rope_theta = rope_theta
        self.inv_freq = 1.0 / (rope_theta ** np.arange(0, 1, 4 / self.head_dim, dtype=np.float32))
        self._cache: dict[tuple[int, int, mx.Dtype], tuple[mx.array, mx.array]] = {}

    def get_cos_sin(self, height: int, width: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        key = (height, width, dtype)
        if key in self._cache:
            return self._cache[key]
        h_p = height // self.patch_size
        w_p = width // self.patch_size
        coords_h = np.arange(0.5, h_p, dtype=np.float32) / h_p
        coords_w = np.arange(0.5, w_p, dtype=np.float32) / w_p
        grid_h, grid_w = np.meshgrid(coords_h, coords_w, indexing="ij")
        coords = np.stack([grid_h, grid_w], axis=-1).reshape(-1, 2)
        coords = 2.0 * coords - 1.0  # [-1, +1]
        angles = 2.0 * math.pi * coords[:, :, None] * self.inv_freq[None, None, :]
        angles = angles.reshape(angles.shape[0], -1)  # (N_patch, head_dim // 2)
        angles = np.tile(angles, (1, 2))  # (N_patch, head_dim)
        cos = mx.array(np.cos(angles)[None, None, :, :], dtype=dtype)
        sin = mx.array(np.sin(angles)[None, None, :, :], dtype=dtype)
        self._cache[key] = (cos, sin)
        return cos, sin


class DINOv3LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lambda1 = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return x * self.lambda1


class DINOv3Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, q_bias: bool = True, k_bias: bool = False, v_bias: bool = True, o_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim, bias=q_bias)
        self.k_proj = nn.Linear(dim, dim, bias=k_bias)
        self.v_proj = nn.Linear(dim, dim, bias=v_bias)
        self.o_proj = nn.Linear(dim, dim, bias=o_bias)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, num_prefix: int) -> mx.array:
        b, n, _ = x.shape
        q = self.q_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        q, k = _apply_rope(q, k, cos, sin, num_prefix)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out.transpose(0, 2, 1, 3).reshape(b, n, -1)
        return self.o_proj(out)


class DINOv3GatedMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, bias: bool = True):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DINOv3MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, bias: bool = True):
        super().__init__()
        self.up_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.gelu(self.up_proj(x)))


class DINOv3Block(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["hidden_size"]
        eps = cfg.get("layer_norm_eps", 1e-5)
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attention = DINOv3Attention(
            dim,
            cfg["num_attention_heads"],
            q_bias=cfg.get("query_bias", True),
            k_bias=cfg.get("key_bias", False),
            v_bias=cfg.get("value_bias", True),
            o_bias=cfg.get("proj_bias", True),
        )
        self.layer_scale1 = DINOv3LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        if cfg.get("use_gated_mlp", False):
            self.mlp = DINOv3GatedMLP(dim, cfg["intermediate_size"], bias=cfg.get("mlp_bias", True))
        else:
            self.mlp = DINOv3MLP(dim, cfg["intermediate_size"], bias=cfg.get("mlp_bias", True))
        self.layer_scale2 = DINOv3LayerScale(dim)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, num_prefix: int) -> mx.array:
        x = x + self.layer_scale1(self.attention(self.norm1(x), cos, sin, num_prefix))
        x = x + self.layer_scale2(self.mlp(self.norm2(x)))
        return x


class DINOv3Embeddings(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["hidden_size"]
        p = cfg["patch_size"]
        self.num_register_tokens = cfg.get("num_register_tokens", 4)
        self.patch_embeddings = nn.Conv2d(cfg.get("num_channels", 3), dim, kernel_size=p, stride=p, bias=True)
        self.cls_token = mx.zeros((1, 1, dim))
        self.register_tokens = mx.zeros((1, self.num_register_tokens, dim))
        self.mask_token = mx.zeros((1, 1, dim))

    def __call__(self, x_nhwc: mx.array) -> mx.array:
        b = x_nhwc.shape[0]
        patches = self.patch_embeddings(x_nhwc)
        patches = patches.reshape(b, -1, patches.shape[-1])
        cls = mx.broadcast_to(self.cls_token, (b, 1, cls_dim := self.cls_token.shape[-1]))
        regs = mx.broadcast_to(self.register_tokens, (b, self.num_register_tokens, cls_dim))
        return mx.concatenate([cls, regs, patches], axis=1)


class DINOv3FeatureExtractorMLX(nn.Module):
    """Pure MLX port of upstream Direct3D-V3 DINOv3FeatureExtractor."""

    def __init__(self, cfg: dict, feature_layers: tuple[int, ...] = DINO_FEATURE_LAYERS):
        super().__init__()
        self.cfg = cfg
        self.feature_layers = set(feature_layers)
        self.num_prefix = 1 + cfg.get("num_register_tokens", 4)
        self.embeddings = DINOv3Embeddings(cfg)
        self.layer = [DINOv3Block(cfg) for _ in range(cfg["num_hidden_layers"])]
        self.norm = nn.LayerNorm(cfg["hidden_size"], eps=cfg.get("layer_norm_eps", 1e-5))
        self.rope = DINOv3RoPEEmbedding(
            cfg["hidden_size"], cfg["num_attention_heads"], cfg["patch_size"], cfg.get("rope_theta", 100.0)
        )

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, *, dtype: mx.Dtype = mx.bfloat16) -> "DINOv3FeatureExtractorMLX":
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        model = cls(cfg)
        st_path = model_dir / "model.safetensors"
        weights: list[tuple[str, mx.array]] = []
        with safe_open(str(st_path), framework="np", device="cpu") as f:
            keys = set(f.keys())
            for k in sorted(keys):
                arr = f.get_tensor(k)
                if k == "embeddings.patch_embeddings.weight":
                    # PyTorch OIHW -> MLX OHWI
                    arr = np.transpose(arr, (0, 2, 3, 1))
                # Handle optional 'model.' prefix if present.
                mk = k[6:] if k.startswith("model.") else k
                weights.append((mk, mx.array(arr).astype(dtype)))
        model.load_weights(weights, strict=False)
        mx.eval(model.parameters())
        model.eval()
        return model

    def preprocess(self, image_chw_float: np.ndarray, image_size: int) -> mx.array:
        """Resize with bicubic (matching PIL/torch bicubic) and ImageNet-normalize -> NHWC."""
        # image_chw_float: (1, 3, H, W) in [0, 1]
        img = image_chw_float[0]
        if img.shape[1] != image_size or img.shape[2] != image_size:
            chw_u8 = None
            hwc = np.transpose(img, (1, 2, 0)).astype(np.float32)
            # PIL bicubic on float channels matches torch bicubic + antialias closely.
            channels = []
            for c in range(3):
                pil_c = Image.fromarray(hwc[:, :, c], mode="F")
                resized = pil_c.resize((image_size, image_size), resample=Image.Resampling.BICUBIC)
                channels.append(np.asarray(resized, dtype=np.float32))
            hwc = np.stack(channels, axis=-1)
        else:
            hwc = np.transpose(img, (1, 2, 0)).astype(np.float32)
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)[None, None, :]
        std = np.array(IMAGENET_STD, dtype=np.float32)[None, None, :]
        hwc = (hwc - mean) / std
        dtype = self.embeddings.patch_embeddings.weight.dtype
        return mx.array(hwc[None, :, :, :], dtype=dtype)

    def __call__(self, image_chw_float: np.ndarray, image_size: int) -> mx.array:
        x_nhwc = self.preprocess(image_chw_float, image_size)
        dtype = x_nhwc.dtype
        cos, sin = self.rope.get_cos_sin(image_size, image_size, dtype)
        tokens = self.embeddings(x_nhwc)
        features = []
        for depth, blk in enumerate(self.layer, start=1):
            tokens = blk(tokens, cos, sin, self.num_prefix)
            if depth in self.feature_layers:
                features.append(self.norm(tokens))
        out = mx.concatenate(features, axis=-1)
        mx.eval(out)
        return out
