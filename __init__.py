"""
ComfyUI-Trellis2Apple — experimental TRELLIS.2 MLX nodes for Apple Silicon.

This node pack wraps Pedro Naugusto's trellis2-apple MLX backend:
  LoadImage -> Trellis2AppleLoader -> Trellis2AppleGenerate -> Trellis2AppleExport -> Preview3D
"""

from .nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    TYPE_PIPELINE,
    TYPE_MESH,
)

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "TYPE_PIPELINE",
    "TYPE_MESH",
]
