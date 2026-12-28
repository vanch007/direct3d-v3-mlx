"""Unified memory profiling, stage lifecycle offloading, and quantization helpers for MLX."""

from __future__ import annotations

import gc
import resource
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import mlx.core as mx
import mlx.nn as nn


def get_rss_gb() -> float:
    """Return current/peak process RSS in decimal GB."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes.
    scale = 1.0 if sys.platform == "darwin" else 1024.0
    return (ru * scale) / 1e9


def get_mlx_active_gb() -> float:
    return mx.get_active_memory() / 1e9


def get_mlx_peak_gb() -> float:
    return mx.get_peak_memory() / 1e9


def get_mlx_cache_gb() -> float:
    return mx.get_cache_memory() / 1e9


def clear_mlx_memory() -> None:
    gc.collect()
    mx.clear_cache()


def quantize_linear_layers(
    module: nn.Module,
    mode: str = "none",
    *,
    group_size: int = 64,
    exclude_substrings: tuple[str, ...] = ("t_embedder", "x_embedder", "out_proj", "final_layer", "input_proj", "compact_proj", "compact_unproj", "adaLN", "patch_embeddings", "outlayer", "coordinate_input"),
) -> nn.Module:
    """Quantize safe nn.Linear layers to q8 or q4 while preserving norms/embeddings/heads."""
    if mode in ("none", "bf16", "fp16", None):
        return module
    bits_map = {"q8": 8, "int8": 8, "8bit": 8, "q4": 4, "int4": 4, "4bit": 4}
    key = mode.lower()
    if key not in bits_map:
        raise ValueError(f"Unsupported quant mode {mode!r}; expected none|q8|q4.")
    bits = bits_map[key]

    def _predicate(path: str, m: nn.Module) -> bool:
        if not isinstance(m, nn.Linear):
            return False
        if any(s in path for s in exclude_substrings):
            return False
        # nn.quantize requires input dim divisible by group_size.
        return m.weight.shape[-1] % group_size == 0 and m.weight.shape[0] >= 64

    nn.quantize(module, group_size=group_size, bits=bits, class_predicate=_predicate)
    return module


@dataclass
class StageMetric:
    name: str
    seconds: float
    mlx_active_before_gb: float
    mlx_active_after_gb: float
    mlx_peak_gb: float
    rss_peak_gb: float
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "stage": self.name,
            "seconds": round(self.seconds, 3),
            "mlx_active_before_gb": round(self.mlx_active_before_gb, 3),
            "mlx_active_after_gb": round(self.mlx_active_after_gb, 3),
            "mlx_peak_gb": round(self.mlx_peak_gb, 3),
            "rss_peak_gb": round(self.rss_peak_gb, 3),
            **self.extra,
        }


class MemoryProfiler:
    def __init__(self) -> None:
        self.stages: list[StageMetric] = []

    @contextmanager
    def stage(self, name: str) -> Iterator[dict]:
        mx.reset_peak_memory()
        before = get_mlx_active_gb()
        extra: dict = {}
        t0 = time.perf_counter()
        try:
            yield extra
        finally:
            mx.synchronize()
            dt = time.perf_counter() - t0
            metric = StageMetric(
                name=name,
                seconds=dt,
                mlx_active_before_gb=before,
                mlx_active_after_gb=get_mlx_active_gb(),
                mlx_peak_gb=get_mlx_peak_gb(),
                rss_peak_gb=get_rss_gb(),
                extra=extra,
            )
            self.stages.append(metric)
            print(
                f"[prof] {name}: {dt:.2f}s | peak={metric.mlx_peak_gb:.2f} GB | "
                f"active={metric.mlx_active_after_gb:.2f} GB | rss_hwm={metric.rss_peak_gb:.2f} GB"
                + (f" | {extra}" if extra else ""),
                flush=True,
            )

    def summary(self) -> dict:
        return {
            "total_seconds": round(sum(s.seconds for s in self.stages), 3),
            "max_mlx_peak_gb": round(max((s.mlx_peak_gb for s in self.stages), default=0.0), 3),
            "max_rss_peak_gb": round(max((s.rss_peak_gb for s in self.stages), default=0.0), 3),
            "stages": [s.to_dict() for s in self.stages],
        }
