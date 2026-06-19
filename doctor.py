#!/usr/bin/env python3
"""Check whether the current Python env can run ComfyUI-Trellis2Apple."""

from __future__ import annotations

import importlib
import json
import os
import platform
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "config.json"

IMPORTS = [
    "torch",
    "torchvision",
    "transformers",
    "mlx.core",
    "safetensors",
    "huggingface_hub",
    "PIL",
    "numpy",
    "trimesh",
    "xatlas",
    "fast_simplification",
    "pygltflib",
    "cv2",
    "scipy",
    "einops",
    "o_voxel",
    "o_voxel.postprocess",
]

GATED_MODELS = [
    "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "briaai/RMBG-2.0",
]


def ok(message: str) -> None:
    print(f"[OK]   {message}")


def warn(message: str) -> None:
    print(f"[WARN] {message}")


def fail(message: str) -> None:
    print(f"[FAIL] {message}")


def looks_like(path: Path) -> bool:
    return (
        (path / "mlx_backend" / "pipeline.py").is_file()
        and (path / "trellis2" / "pipelines" / "trellis2_image_to_3d.py").is_file()
        and (path / "o-voxel" / "o_voxel" / "postprocess.py").is_file()
    )


def configured_path() -> Path | None:
    env_path = os.environ.get("TRELLIS2_APPLE_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        if data.get("trellis2_apple_path"):
            return Path(data["trellis2_apple_path"]).expanduser().resolve()
    root = ROOT
    for _ in range(8):
        for rel in ("trellis2-apple", "../trellis2-apple", "../../trellis2-apple"):
            candidate = (root / rel).resolve()
            if looks_like(candidate):
                return candidate
        if root.parent == root:
            break
        root = root.parent
    return None


def check_import(name: str) -> bool:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        fail(f"import {name}: {exc}")
        return False
    version = getattr(module, "__version__", None)
    ok(f"import {name}" + (f" ({version})" if version else ""))
    return True


def check_huggingface() -> None:
    try:
        from huggingface_hub import HfApi, get_token
    except Exception as exc:
        fail(f"huggingface_hub import failed: {exc}")
        return
    token = get_token()
    if not token:
        warn("No Hugging Face token found. Run: hf auth login")
        return
    ok("Hugging Face token found")
    api = HfApi()
    for model in GATED_MODELS:
        try:
            api.model_info(model, token=token)
            ok(f"Hugging Face can see {model}")
        except Exception as exc:
            warn(f"Could not verify {model}: {exc}")


def check_transformers_version() -> None:
    try:
        import transformers
    except Exception:
        return
    version = getattr(transformers, "__version__", "")
    major = int(version.split(".", 1)[0]) if version and version[0].isdigit() else 0
    if major >= 5:
        warn(
            f"transformers {version} is installed, but trellis2-apple's macOS "
            "requirements specify transformers>=4.40,<5. If pipeline loading "
            "fails, install.py will downgrade it."
        )


def main() -> int:
    print(f"Python: {sys.executable}")
    print(f"Platform: {platform.platform()} ({platform.machine()})")
    if platform.machine() != "arm64":
        warn("This node pack targets Apple Silicon (arm64).")

    path = configured_path()
    if path and looks_like(path):
        ok(f"trellis2-apple path: {path}")
        sys.path.insert(0, str(path))
        sys.path.insert(0, str(path / "o-voxel"))
    elif path:
        fail(f"configured trellis2-apple path does not look right: {path}")
    else:
        warn("No trellis2-apple path configured. Set TRELLIS2_APPLE_PATH or run install.py.")

    failures = 0
    for name in IMPORTS:
        if not check_import(name):
            failures += 1
    check_transformers_version()

    if path and looks_like(path):
        if (path / "weights" / "TRELLIS.2-4B" / "pipeline.json").exists():
            ok("local weights found")
        else:
            warn("local weights not found at trellis2-apple/weights/TRELLIS.2-4B")
        check_import("mlx_backend.pipeline")
        check_import("trellis2.pipelines.trellis2_image_to_3d")

    check_huggingface()
    print()
    if failures:
        print("Doctor found missing imports. Run install.py with ComfyUI's Python.")
        return 1
    print("Doctor finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
