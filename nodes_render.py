"""`Dust Render GLB`: a GLB (Sand3D Execute's output) -> IMAGE, one or four views on white.

The GLB is rendered inside the executor's confined process (execute/render.py), never in ComfyUI's.
One view feeds image-to-image or video nodes, such as FLUX reference images; four views let a vision
model check the object from all sides (the dust_text_vlm_refine_to_glb template).
"""
from __future__ import annotations

from io import BytesIO
import logging

import numpy as np
from PIL import Image
import torch

from comfy_api.latest import IO

from .execute.render import DEFAULT_RENDER_TIMEOUT_S, DEFAULT_VIEWS, MAX_SIZE, MIN_SIZE, VIEWS, render_glb

log = logging.getLogger("comfyui_dust.render")


class DustRenderGLB(IO.ComfyNode):
    """Renders a GLB to a batch of images, one per view, through the confined executor."""

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="DustRenderGLB",
            display_name="Dust Render GLB",
            category="Sandflow/Dust",
            search_aliases=["render glb", "3d to image", "preview image", "turntable", "glb render"],
            description=("Renders a GLB on white, from a three-quarters view above or from four sides. "
                         "Runs Blender (bpy) in the same confined executor as Sand3D Execute."),
            inputs=[
                IO.File3DGLB.Input("GLB", tooltip="The GLB to render, e.g. from Sand3D Execute."),
                IO.Int.Input("size", default=512, min=MIN_SIZE, max=MAX_SIZE, step=64,
                             tooltip="Width and height of the square image, in pixels."),
                IO.Int.Input("timeout_s", default=DEFAULT_RENDER_TIMEOUT_S, min=10, max=1800, step=10,
                             advanced=True, optional=True),
                IO.Boolean.Input("fail_on_error", default=True, advanced=True, optional=True,
                                 tooltip="Stop the workflow when the render fails; off: return no image and the log."),
                IO.Combo.Input("views", options=list(VIEWS), default=DEFAULT_VIEWS, optional=True,
                               tooltip="One image, or a batch of four: front, right side, back, three-quarters."),
            ],
            outputs=[
                IO.Image.Output(display_name="image"),
                IO.String.Output(display_name="log"),
                IO.String.Output(display_name="parts", tooltip=(
                    "Size of the object, bounds of each part in mm, and the parts that touch nothing or are "
                    "hidden in another one.")),
            ],
            hidden=[IO.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, GLB, size, timeout_s=DEFAULT_RENDER_TIMEOUT_S, fail_on_error=True,
                views=DEFAULT_VIEWS) -> IO.NodeOutput:
        result = render_glb(GLB.get_data().getvalue(), size=size, views=views, timeout=timeout_s,
                            interrupted=_processing_interrupted)
        report = f"status: {result.status}\nerror: {result.error}\n{result.log.strip()[-4000:]}".rstrip()
        if not result.ok:
            if result.status == "ERR_INTERRUPTED":
                import comfy.model_management
                comfy.model_management.throw_exception_if_processing_interrupted()
            if fail_on_error:
                raise RuntimeError(f"Dust Render GLB: {result.status}: {result.error}\n{report}")
            return IO.NodeOutput(None, report, "")
        images = [np.asarray(_composite_on_white(png), dtype=np.float32) / 255.0 for png in result.pngs]
        tensor = torch.from_numpy(np.stack(images))
        log.info("Dust Render GLB: %d image(s) of %dx%d", len(images), size, size)
        return IO.NodeOutput(tensor, report, result.parts)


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
