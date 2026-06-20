"""ComfyUI nodes for Pedro Naugusto's TRELLIS.2 Apple/MLX backend."""

from __future__ import annotations

import numpy as np
import torch

from . import _apple


CATEGORY = "Trellis2Apple"
TYPE_PIPELINE = "TRELLIS2_APPLE_PIPELINE"
TYPE_MESH = "TRELLIS2_APPLE_MESH"

PIPELINE_TYPE_CHOICES = [
    "512 - fast",
    "1024_cascade - higher quality",
    "1536_cascade - experimental",
]

PIPELINE_TYPE_MAP = {
    "512 - fast": "512",
    "1024_cascade - higher quality": "1024_cascade",
    "1536_cascade - experimental": "1536_cascade",
}


def _tensor_to_pil(image_tensor: torch.Tensor):
    from PIL import Image as PILImage

    if image_tensor.dim() == 4:
        image_tensor = image_tensor[0]
    arr = (image_tensor.cpu().float().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return PILImage.fromarray(arr)


class Trellis2AppleLoader:
    DESCRIPTION = (
        "Loads Pedro Naugusto's trellis2-apple MLX pipeline.\n\n"
        "This is experimental and separate from ComfyUI-TrellisMac. It expects "
        "a local trellis2-apple checkout and local weights at weights/TRELLIS.2-4B "
        "unless weights_path is set."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "weights_path": (
                    "STRING",
                    {"default": "auto", "multiline": False},
                ),
                "reload": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "trellis2_apple_path": (
                    "STRING",
                    {"default": "auto", "multiline": False},
                ),
            },
        }

    RETURN_TYPES = (TYPE_PIPELINE,)
    RETURN_NAMES = ("pipeline",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, weights_path="auto", reload=False, trellis2_apple_path="auto"):
        if trellis2_apple_path.strip().lower() not in ("", "auto"):
            _apple.save_trellis2_apple_path(trellis2_apple_path)
        if reload:
            _apple.clear_cache()
        return (_apple.get_pipeline(weights_path=weights_path, reload=reload),)


class Trellis2AppleGenerate:
    DESCRIPTION = (
        "Runs image-to-3D generation through the trellis2-apple MLX backend.\n\n"
        "Simple mode uses the direct-tested defaults: 12 steps per stage and "
        "guidance 7.5/7.5/1.0. Use the Advanced node for manual sampler values."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": (TYPE_PIPELINE,),
                "image": ("IMAGE",),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
                "pipeline_type": (PIPELINE_TYPE_CHOICES,),
            },
        }

    RETURN_TYPES = (TYPE_MESH,)
    RETURN_NAMES = ("mesh",)
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(
        self,
        pipeline,
        image,
        seed,
        pipeline_type,
    ):
        return _generate_with_params(
            pipeline,
            image,
            seed,
            pipeline_type,
            ss_guidance=7.5,
            ss_steps=12,
            shape_guidance=7.5,
            shape_steps=12,
            tex_guidance=1.0,
            tex_steps=12,
        )


def _generate_with_params(
    pipeline,
    image,
    seed,
    pipeline_type,
    ss_guidance,
    ss_steps,
    shape_guidance,
    shape_steps,
    tex_guidance,
    tex_steps,
):
        pil_img = _tensor_to_pil(image)
        pipeline_value = PIPELINE_TYPE_MAP[pipeline_type]
        print(
            "[Trellis2Apple] generate "
            f"pipeline_type={pipeline_value!r} seed={seed} "
            f"steps={ss_steps}/{shape_steps}/{tex_steps}",
            flush=True,
        )

        outputs = pipeline.run(
            pil_img,
            seed=int(seed),
            sparse_structure_sampler_params={
                "steps": int(ss_steps),
                "guidance_strength": float(ss_guidance),
            },
            shape_slat_sampler_params={
                "steps": int(shape_steps),
                "guidance_strength": float(shape_guidance),
            },
            tex_slat_sampler_params={
                "steps": int(tex_steps),
                "guidance_strength": float(tex_guidance),
            },
            pipeline_type=pipeline_value,
        )
        mesh = outputs[0] if isinstance(outputs, list) else outputs
        return (mesh,)


class Trellis2AppleGenerateAdvanced:
    DESCRIPTION = (
        "Advanced sampler controls for the trellis2-apple MLX backend.\n\n"
        "Use this only when you want to tune guidance/steps manually."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": (TYPE_PIPELINE,),
                "image": ("IMAGE",),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
                "pipeline_type": (PIPELINE_TYPE_CHOICES,),
                "ss_guidance": ("FLOAT", {"default": 7.5, "min": 0.0, "max": 20.0, "step": 0.1}),
                "ss_steps": ("INT", {"default": 12, "min": 1, "max": 50}),
                "shape_guidance": ("FLOAT", {"default": 7.5, "min": 0.0, "max": 20.0, "step": 0.1}),
                "shape_steps": ("INT", {"default": 12, "min": 1, "max": 50}),
                "tex_guidance": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "tex_steps": ("INT", {"default": 12, "min": 1, "max": 50}),
            },
        }

    RETURN_TYPES = (TYPE_MESH,)
    RETURN_NAMES = ("mesh",)
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(
        self,
        pipeline,
        image,
        seed,
        pipeline_type,
        ss_guidance,
        ss_steps,
        shape_guidance,
        shape_steps,
        tex_guidance,
        tex_steps,
    ):
        return _generate_with_params(
            pipeline,
            image,
            seed,
            pipeline_type,
            ss_guidance,
            ss_steps,
            shape_guidance,
            shape_steps,
            tex_guidance,
            tex_steps,
        )


class Trellis2AppleExport:
    DESCRIPTION = (
        "Exports a trellis2-apple MeshWithVoxel to GLB using o_voxel.postprocess.to_glb.\n\n"
        "Use GLB for ComfyUI Preview3D. Higher decimation/texture settings may need "
        "more memory and time."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": (TYPE_MESH,),
                "filename_prefix": (
                    "STRING",
                    {"default": "Trellis2Apple/3D", "multiline": False},
                ),
                "decimation_target": ("INT", {"default": 300000, "min": 100000, "max": 2000000, "step": 10000}),
                "texture_size": (["1024", "2048", "4096", "512"],),
                "remesh": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("glb_path", "relative_path")
    FUNCTION = "export"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def export(self, mesh, filename_prefix, decimation_target, texture_size, remesh):
        import folder_paths
        import o_voxel
        from pathlib import Path

        full_output_folder, filename, counter, subfolder, _prefix = (
            folder_paths.get_save_image_path(
                filename_prefix, folder_paths.get_output_directory()
            )
        )
        out_dir = Path(full_output_folder)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{filename}_{counter:05}_.glb"

        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=mesh.layout,
            voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=int(decimation_target),
            texture_size=int(texture_size),
            remesh=bool(remesh),
            verbose=True,
        )
        glb.export(str(out_path))

        relative_path = Path(subfolder) / f"{filename}_{counter:05}_.glb"
        return (str(out_path), str(relative_path))


NODE_CLASS_MAPPINGS = {
    "Trellis2AppleLoader": Trellis2AppleLoader,
    "Trellis2AppleGenerate": Trellis2AppleGenerate,
    "Trellis2AppleGenerateAdvanced": Trellis2AppleGenerateAdvanced,
    "Trellis2AppleExport": Trellis2AppleExport,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Trellis2AppleLoader": "Load Trellis2 Apple MLX Pipeline",
    "Trellis2AppleGenerate": "Trellis2 Apple MLX Image to 3D",
    "Trellis2AppleGenerateAdvanced": "Trellis2 Apple MLX Image to 3D (Advanced)",
    "Trellis2AppleExport": "Export Trellis2 Apple Mesh",
}
