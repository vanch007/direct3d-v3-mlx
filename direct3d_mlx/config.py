"""Runtime path and environment configuration with zero hardcoded user paths."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NATIVE_BUILD_DIR = PROJECT_ROOT / "native" / "build"

DEFAULT_DIRECT3D_REPO = "wushuang98/Direct3D-V3-1.1"
DEFAULT_VECSHAPE_REPO = "wushuang98/VecShape"
DEFAULT_DINOV3_REPO = "visualbruno/dinov3-vith16plus-pretrain-lvd1689m"
DEFAULT_DINOV2_REPO = "facebook/dinov2-large"
DEFAULT_BIREFNET_REPO = "ZhengPeng7/BiRefNet"

RESOLUTIONS = (512, 1024, 1536)
TEXTURE_RESOLUTIONS = (256, 512, 1024, 1536)
DEFAULT_MAX_TOKENS = 180_000
DEFAULT_TARGET_FACES = 2_000_000


def resolve_models_root(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("DIRECT3D_MODELS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (PROJECT_ROOT / "models").resolve()


def resolve_component_dir(models_root: Path, subdir: str) -> Path:
    candidate = models_root / subdir
    if not candidate.exists():
        raise FileNotFoundError(
            f"Missing model directory: {candidate}. "
            "Run scripts/download_models.py or pass --models-dir / DIRECT3D_MODELS_DIR."
        )
    return candidate
