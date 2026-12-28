"""Pure MLX DINOv2-Large feature extractor for VecShape Stage 1."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image
from safetensors import safe_open

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOv2LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lambda1 = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return x * self.lambda1


class DINOv2SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.query = nn.Linear(dim, dim, bias=bias)
        self.key = nn.Linear(dim, dim, bias=bias)
        self.value = nn.Linear(dim, dim, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        b, n, _ = x.shape
        q = self.query(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.key(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.value(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return out.transpose(0, 2, 1, 3).reshape(b, n, -1)


class DINOv2Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, bias: bool = True):
        super().__init__()
        self.attention = DINOv2SelfAttention(dim, num_heads, bias=bias)
        self.dense = nn.Linear(dim, dim)

    def __call__(self, x: mx.array) -> mx.array:
        return self.dense(self.attention(x))


class DINOv2MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: int = 4):
        super().__init__()
        hidden = dim * mlp_ratio
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


class DINOv2Layer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["hidden_size"]
        eps = cfg.get("layer_norm_eps", 1e-6)
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attention = DINOv2Attention(dim, cfg["num_attention_heads"], bias=cfg.get("qkv_bias", True))
        self.layer_scale1 = DINOv2LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = DINOv2MLP(dim, cfg.get("mlp_ratio", 4))
        self.layer_scale2 = DINOv2LayerScale(dim)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.layer_scale1(self.attention(self.norm1(x)))
        x = x + self.layer_scale2(self.mlp(self.norm2(x)))
        return x


class DINOv2FeatureExtractorMLX(nn.Module):
    """Pure MLX DINOv2-Large matching HF Dinov2Model weights."""

    def __init__(self, cfg: dict, image_size: int = 518):
        super().__init__()
        self.cfg = cfg
        self.image_size = image_size
        self.patch_size = cfg["patch_size"]
        dim = cfg["hidden_size"]
        n_patches = (cfg["image_size"] // self.patch_size) ** 2
        self.cls_token = mx.zeros((1, 1, dim))
        self.position_embeddings = mx.zeros((1, n_patches + 1, dim))
        self.projection = nn.Conv2d(3, dim, kernel_size=self.patch_size, stride=self.patch_size, bias=True)
        self.layers = [DINOv2Layer(cfg) for _ in range(cfg["num_hidden_layers"])]
        self.layernorm = nn.LayerNorm(dim, eps=cfg.get("layer_norm_eps", 1e-6))

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, *, image_size: int = 518, dtype: mx.Dtype = mx.float16) -> "DINOv2FeatureExtractorMLX":
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        model = cls(cfg, image_size=image_size)
        st_path = model_dir / "model.safetensors"
        weights: list[tuple[str, mx.array]] = []
        with safe_open(str(st_path), framework="np", device="cpu") as f:
            for k in sorted(f.keys()):
                arr = f.get_tensor(k)
                mk = k
                if mk == "embeddings.cls_token":
                    mk = "cls_token"
                elif mk == "embeddings.position_embeddings":
                    mk = "position_embeddings"
                elif mk == "embeddings.mask_token":
                    continue
                elif mk == "embeddings.patch_embeddings.projection.weight":
                    mk = "projection.weight"
                    arr = np.transpose(arr, (0, 2, 3, 1))
                elif mk == "embeddings.patch_embeddings.projection.bias":
                    mk = "projection.bias"
                elif mk.startswith("encoder.layer."):
                    parts = mk[len("encoder.layer."):].split(".")
                    idx = parts[0]
                    rest = ".".join(parts[1:])
                    rest = rest.replace("attention.output.dense", "attention.dense")
                    mk = f"layers.{idx}.{rest}"
                weights.append((mk, mx.array(arr).astype(dtype)))
        model.load_weights(weights, strict=False)
        mx.eval(model.parameters())
        model.eval()
        return model

    def _interp_pos_embed(self, h_p: int, w_p: int) -> mx.array:
        n_stored = self.position_embeddings.shape[1] - 1
        side = int(round(math.sqrt(n_stored)))
        if h_p == side and w_p == side:
            return self.position_embeddings
        cls_pos = self.position_embeddings[:, :1, :]
        patch_pos = self.position_embeddings[:, 1:, :].reshape(1, side, side, -1)
        pos_np = np.array(patch_pos[0].astype(mx.float32))
        chs = [
            np.asarray(Image.fromarray(pos_np[:, :, c], mode="F").resize((w_p, h_p), Image.Resampling.BICUBIC))
            for c in range(pos_np.shape[-1])
        ]
        patch_interp = mx.array(np.stack(chs, axis=-1).reshape(1, h_p * w_p, -1), dtype=cls_pos.dtype)
        return mx.concatenate([cls_pos, patch_interp], axis=1)

    def __call__(self, image_chw_float: np.ndarray) -> mx.array:
        # image_chw_float: (1, 3, H, W) in [0, 1]
        hwc = np.transpose(image_chw_float[0], (1, 2, 0)).astype(np.float32)
        if hwc.shape[0] != self.image_size or hwc.shape[1] != self.image_size:
            chs = [
                np.asarray(Image.fromarray(hwc[:, :, c], mode="F").resize((self.image_size, self.image_size), Image.Resampling.BICUBIC))
                for c in range(3)
            ]
            hwc = np.stack(chs, axis=-1)
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)[None, None, :]
        std = np.array(IMAGENET_STD, dtype=np.float32)[None, None, :]
        hwc = (hwc - mean) / std
        dtype = self.projection.weight.dtype
        x = mx.array(hwc[None], dtype=dtype)
        patches = self.projection(x)
        h_p, w_p = patches.shape[1], patches.shape[2]
        patches = patches.reshape(1, h_p * w_p, -1)
        tokens = mx.concatenate([self.cls_token, patches], axis=1)
        tokens = tokens + self._interp_pos_embed(h_p, w_p)
        for layer in self.layers:
            tokens = layer(tokens)
        cond = self.layernorm(tokens)
        uncond = mx.zeros_like(cond)
        out = mx.concatenate([cond, uncond], axis=0)
        mx.eval(out)
        return out
