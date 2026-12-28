#!/usr/bin/env python3
"""Fast resumable parallel HTTP Range downloader for Hugging Face model files.

Bypasses slow hf-xet streams by fetching directly over parallel HTTPS byte ranges
and verifying exact Content-Length.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import HfApi, get_token, hf_hub_url

DEFAULT_DINOV3_REPO = "visualbruno/dinov3-vith16plus-pretrain-lvd1689m"
DEFAULT_DIRECT3D_REPO = "wushuang98/Direct3D-V3-1.1"
DEFAULT_VECSHAPE_REPO = "wushuang98/VecShape"
DEFAULT_DINOV2_REPO = "facebook/dinov2-large"
DEFAULT_BIREFNET_REPO = "ZhengPeng7/BiRefNet"


def _auth_headers() -> dict[str, str]:
    tok = get_token()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _probe_url(url: str, headers: dict[str, str]) -> tuple[int, str]:
    req = urllib.request.Request(url, method="HEAD", headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        cl = resp.headers.get("Content-Length")
        final_url = resp.geturl()
    if not cl:
        # Follow redirect with 1-byte range to get total size.
        req2 = urllib.request.Request(final_url, headers={**headers, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req2, timeout=30) as resp2:
            cr = resp2.headers.get("Content-Range", "")
            cl = cr.split("/")[-1] if "/" in cr else None
            final_url = resp2.geturl()
    if not cl:
        raise RuntimeError(f"Could not determine Content-Length for {url}")
    return int(cl), final_url


def download_file_parallel(
    repo: str,
    filename: str,
    dest: Path,
    *,
    workers: int = 8,
    chunk_mb: int = 16,
    base_url: str = "https://huggingface.co",
) -> None:
    target = dest / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    headers = _auth_headers()
    url = f"{base_url.rstrip('/')}/{repo}/resolve/main/{filename}"

    # Check expected size from HF API quickly (or HEAD).
    total_size, final_url = _probe_url(url, headers if "huggingface.co" in base_url else {})
    if target.exists() and target.stat().st_size == total_size:
        print(f"[skip] {repo}/{filename} ({total_size / 1e9:.3f} GB)", flush=True)
        return

    if total_size < 16 * 1024 * 1024 or workers <= 1:
        t0 = time.perf_counter()
        req = urllib.request.Request(final_url)
        tmp = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            while buf := r.read(1024 * 1024):
                f.write(buf)
        tmp.replace(target)
        print(f"[done] {repo}/{filename} ({total_size / 1e9:.3f} GB in {time.perf_counter() - t0:.1f}s)", flush=True)
        return

    part_dir = target.parent / f".parts_{target.name}"
    part_dir.mkdir(parents=True, exist_ok=True)
    chunk_bytes = chunk_mb * 1024 * 1024
    ranges = []
    pos = 0
    idx = 0
    while pos < total_size:
        end = min(total_size - 1, pos + chunk_bytes - 1)
        ranges.append((idx, pos, end))
        pos = end + 1
        idx += 1

    print(f"[get]  {repo}/{filename} ({total_size / 1e9:.3f} GB, {len(ranges)} chunks x {workers} workers)", flush=True)
    t0 = time.perf_counter()
    lock = threading.Lock()
    done_bytes = 0
    last_log = [t0]

    def _fetch(item: tuple[int, int, int]) -> int:
        nonlocal done_bytes
        cidx, start, end = item
        expected = end - start + 1
        pfile = part_dir / f"{cidx:05d}.part"
        if pfile.exists() and pfile.stat().st_size == expected:
            with lock:
                done_bytes += expected
            return expected
        for attempt in range(6):
            try:
                existing = pfile.stat().st_size if pfile.exists() else 0
                if existing > expected:
                    pfile.unlink()
                    existing = 0
                cur_start = start + existing
                req_h = {"Range": f"bytes={cur_start}-{end}"}
                # Re-resolve fresh signed URL on retries if needed.
                dl_url = final_url if attempt < 2 else url
                if dl_url == url and "huggingface.co" in base_url:
                    req_h.update(headers)
                req = urllib.request.Request(dl_url, headers=req_h)
                mode = "ab" if existing > 0 else "wb"
                with urllib.request.urlopen(req, timeout=60) as resp, open(pfile, mode) as f:
                    while True:
                        buf = resp.read(512 * 1024)
                        if not buf:
                            break
                        f.write(buf)
                        with lock:
                            done_bytes += len(buf)
                            now = time.perf_counter()
                            if now - last_log[0] >= 10.0:
                                elapsed = max(now - t0, 1e-3)
                                spd = done_bytes / elapsed / 1e6
                                pct = 100.0 * done_bytes / total_size
                                print(f"  {filename}: {pct:5.1f}% ({done_bytes/1e9:.2f}/{total_size/1e9:.2f} GB) @ {spd:.2f} MB/s", flush=True)
                                last_log[0] = now
                if pfile.stat().st_size == expected:
                    return expected
            except Exception as exc:
                if attempt == 5:
                    raise RuntimeError(f"Chunk {cidx} ({start}-{end}) failed after 6 attempts: {exc}") from exc
                time.sleep(min(10, 1.5 * (attempt + 1)))
        raise RuntimeError(f"Chunk {cidx} incomplete")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch, it) for it in ranges]
        for fut in as_completed(futs):
            fut.result()

    # Assemble cleanly and remove part dir.
    tmp_out = target.with_suffix(target.suffix + ".assembling")
    with open(tmp_out, "wb") as out:
        for cidx, _, _ in ranges:
            pfile = part_dir / f"{cidx:05d}.part"
            with open(pfile, "rb") as src:
                while buf := src.read(4 * 1024 * 1024):
                    out.write(buf)
    if tmp_out.stat().st_size != total_size:
        raise RuntimeError(f"Assembled size mismatch: {tmp_out.stat().st_size} != {total_size}")
    tmp_out.replace(target)
    shutil.rmtree(part_dir, ignore_errors=True)
    dt = time.perf_counter() - t0
    print(f"[done] {repo}/{filename} ({total_size / 1e9:.3f} GB in {dt:.1f}s, {total_size/dt/1e6:.2f} MB/s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(os.environ.get("DIRECT3D_MODELS_DIR", "./models")),
    )
    parser.add_argument("--dinov3-repo", default=DEFAULT_DINOV3_REPO)
    parser.add_argument("--base-url", default="https://huggingface.co")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["dinov3", "d3d_512", "d3d_1024", "d3d_tex1024", "d3d_1536", "dinov2", "birefnet", "vecshape"],
        choices=["dinov3", "d3d_512", "d3d_1024", "d3d_tex1024", "d3d_1536", "dinov2", "birefnet", "vecshape"],
    )
    args = parser.parse_args()
    root = args.models_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    d3d = root / "Direct3D-V3-1.1"
    for stage in args.stages:
        if stage == "dinov3":
            files = ["config.json", "preprocessor_config.json", "LICENSE", "model.safetensors"]
            for fn in files:
                download_file_parallel(args.dinov3_repo, fn, root / "dinov3-vith16plus", workers=args.workers, base_url=args.base_url)
        elif stage == "d3d_512":
            for fn in ["config.json", "model_index.json", "shape_transformers_512/config.json", "shape_transformers_512/model.safetensors"]:
                download_file_parallel(DEFAULT_DIRECT3D_REPO, fn, d3d, workers=args.workers, base_url=args.base_url)
        elif stage == "d3d_1024":
            for fn in ["shape_transformers_1024/config.json", "shape_transformers_1024/model.safetensors"]:
                download_file_parallel(DEFAULT_DIRECT3D_REPO, fn, d3d, workers=args.workers, base_url=args.base_url)
        elif stage == "d3d_tex1024":
            for fn in ["texture_transformers_1024/config.json", "texture_transformers_1024/model.safetensors"]:
                download_file_parallel(DEFAULT_DIRECT3D_REPO, fn, d3d, workers=args.workers, base_url=args.base_url)
        elif stage == "d3d_1536":
            for fn in ["shape_transformers_1536/config.json", "shape_transformers_1536/model.safetensors"]:
                download_file_parallel(DEFAULT_DIRECT3D_REPO, fn, d3d, workers=args.workers, base_url=args.base_url)
        elif stage == "dinov2":
            for fn in ["config.json", "preprocessor_config.json", "model.safetensors"]:
                download_file_parallel(DEFAULT_DINOV2_REPO, fn, root / "dinov2-large", workers=args.workers, base_url=args.base_url)
        elif stage == "birefnet":
            for fn in ["config.json", "BiRefNet_config.py", "birefnet.py", "model.safetensors"]:
                download_file_parallel(DEFAULT_BIREFNET_REPO, fn, root / "BiRefNet", workers=args.workers, base_url=args.base_url)
        elif stage == "vecshape":
            for fn in ["config.json", "model_index.json", "dit/config.json", "dit/model.safetensors", "vae_decoder/config.json", "vae_decoder/model.safetensors"]:
                download_file_parallel(DEFAULT_VECSHAPE_REPO, fn, root / "VecShape", workers=args.workers, base_url=args.base_url)
    print("ALL REQUESTED DOWNLOADS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
