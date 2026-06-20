"""Path resolution and cached MLX pipeline loading for ComfyUI-Trellis2Apple."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "config.json"

_PIPELINE_CACHE: dict[tuple[str, str], object] = {}


def looks_like_trellis2_apple(path: Path) -> bool:
    return (
        (path / "mlx_backend" / "pipeline.py").is_file()
        and (path / "trellis2" / "pipelines" / "trellis2_image_to_3d.py").is_file()
        and (path / "o-voxel" / "o_voxel" / "postprocess.py").is_file()
    )


def save_trellis2_apple_path(path: str) -> None:
    if path.strip().lower() in ("", "auto"):
        return
    CONFIG_FILE.write_text(
        json.dumps({"trellis2_apple_path": os.path.expanduser(path)}, indent=2) + "\n",
        encoding="utf-8",
    )


def resolve_trellis2_apple_path() -> Path:
    candidates: list[tuple[str, Path]] = []

    env_path = os.environ.get("TRELLIS2_APPLE_PATH")
    if env_path:
        candidates.append(("TRELLIS2_APPLE_PATH", Path(env_path).expanduser()))

    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
        if data.get("trellis2_apple_path"):
            candidates.append(("config.json", Path(data["trellis2_apple_path"]).expanduser()))

    root = ROOT
    for _ in range(8):
        for rel in ("trellis2-apple", "../trellis2-apple", "../../trellis2-apple"):
            candidate = (root / rel).resolve()
            if looks_like_trellis2_apple(candidate):
                candidates.append(("heuristic", candidate))
                break
        if candidates and candidates[-1][0] == "heuristic":
            break
        if root.parent == root:
            break
        root = root.parent

    for source, candidate in candidates:
        candidate = candidate.resolve()
        if looks_like_trellis2_apple(candidate):
            return candidate
        raise RuntimeError(
            f"trellis2-apple path from {source} ({candidate}) does not look right. "
            "Expected mlx_backend/, trellis2/, and o-voxel/."
        )

    raise RuntimeError(
        "Could not locate trellis2-apple. Set TRELLIS2_APPLE_PATH, enter it in "
        "the Loader node, or place trellis2-apple next to this plugin."
    )


def ensure_paths() -> Path:
    root = resolve_trellis2_apple_path()
    root_s = str(root)
    ovoxel_s = str(root / "o-voxel")
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    if ovoxel_s not in sys.path:
        sys.path.insert(0, ovoxel_s)
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    return root


def default_weights_path(root: Path) -> str:
    local_weights = root / "weights" / "TRELLIS.2-4B"
    if (local_weights / "pipeline.json").exists():
        return str(local_weights)
    return str(local_weights)


def get_pipeline(weights_path: str = "", reload: bool = False):
    root = ensure_paths()
    weights_value = weights_path.strip()
    weights = (
        default_weights_path(root)
        if weights_value.lower() in ("", "auto")
        else weights_value
    )
    key = (str(root), weights)

    if reload:
        _PIPELINE_CACHE.pop(key, None)
    if key in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[key]

    from mlx_backend.pipeline import create_mlx_pipeline

    pipeline = create_mlx_pipeline(weights_path=weights)
    _PIPELINE_CACHE[key] = pipeline
    return pipeline


def clear_cache() -> None:
    _PIPELINE_CACHE.clear()
