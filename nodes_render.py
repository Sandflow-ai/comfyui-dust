"""`Dust Render GLB`: a GLB (Sand3D Execute's output) -> IMAGE, a three-quarters view on white.

The GLB is rendered inside the executor's confined process (execute/render.py), never in ComfyUI's.
The image feeds image-to-image or video nodes, such as FLUX reference images.
"""
from __future__ import annotations

from io import BytesIO
import logging

import numpy as np
from PIL import Image
import torch

from comfy_api.latest import IO

from .execute.render import DEFAULT_RENDER_TIMEOUT_S, MAX_SIZE, MIN_SIZE, render_glb

log = logging.getLogger("comfyui_dust.render")


class DustRenderGLB(IO.ComfyNode):
    """Renders a GLB to one image (batch of 1), through the confined executor."""

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="DustRenderGLB",
            display_name="Dust Render GLB",
            category="Sandflow/Dust",
            search_aliases=["render glb", "3d to image", "preview image", "turntable", "glb render"],
            description=("Renders a GLB to a single image from a three-quarters view above, on white. "
                         "Runs Blender (bpy) in the same confined executor as Sand3D Execute."),
            inputs=[
                IO.File3DGLB.Input("GLB", tooltip="The GLB to render, e.g. from Sand3D Execute."),
                IO.Int.Input("size", default=512, min=MIN_SIZE, max=MAX_SIZE, step=64,
                             tooltip="Width and height of the square image, in pixels."),
                IO.Int.Input("timeout_s", default=DEFAULT_RENDER_TIMEOUT_S, min=10, max=1800, step=10,
                             advanced=True, optional=True),
                IO.Boolean.Input("fail_on_error", default=True, advanced=True, optional=True,
                                 tooltip="Stop the workflow when the render fails; off: return no image and the log."),
            ],
            outputs=[
                IO.Image.Output(display_name="image"),
                IO.String.Output(display_name="log"),
            ],
            hidden=[IO.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, GLB, size, timeout_s=DEFAULT_RENDER_TIMEOUT_S, fail_on_error=True) -> IO.NodeOutput:
        result = render_glb(GLB.get_data().getvalue(), size=size, timeout=timeout_s,
                            interrupted=_processing_interrupted)
        report = f"status: {result.status}\nerror: {result.error}\n{result.log.strip()[-4000:]}".rstrip()
        if not result.ok:
            if result.status == "ERR_INTERRUPTED":
                import comfy.model_management
                comfy.model_management.throw_exception_if_processing_interrupted()
            if fail_on_error:
                raise RuntimeError(f"Dust Render GLB: {result.status}: {result.error}\n{report}")
            return IO.NodeOutput(None, report)
        image = _composite_on_white(result.png)
        tensor = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).unsqueeze(0)
        log.info("Dust Render GLB: %dx%d image", image.width, image.height)
        return IO.NodeOutput(tensor, report)


def _composite_on_white(png: bytes) -> Image.Image:
    """The render's transparent background put on white, as the Dust inputs are."""
    rgba = Image.open(BytesIO(png)).convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, rgba).convert("RGB")


def _processing_interrupted() -> bool:
    try:
        import comfy.model_management
        return comfy.model_management.processing_interrupted()
    except Exception:  # noqa: BLE001  (outside ComfyUI, nothing can interrupt)
        return False


NODE_CLASS_MAPPINGS = {"DustRenderGLB": DustRenderGLB}
NODE_DISPLAY_NAME_MAPPINGS = {"DustRenderGLB": "Dust Render GLB"}
