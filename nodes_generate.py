"""Dust generation nodes: views preparation and image/text -> sand3d program.

Load the Dust file (`dust-research-v1-*.safetensors`, in `models/text_encoders/`) with
ComfyUI's own `Load CLIP` node (any type), then:

    Load Image (x1-4) -> Dust Views -> Dust Generate -> program (STRING)

`Dust Generate` builds the exact prompt of the model card (system line, JSON header with
`form` / `joints`, one vision block per view or the text description) and decodes with
the checkpoint's stop tokens, on ComfyUI's native Qwen 3.5 implementation.
"""
import json
import logging

import torch

from .generate import engine, views
from .generate.compatibility import unsupported_quantization
from .generate.prompt import FORMS, MAX_VIEWS, header

CATEGORY = "Sandflow/Dust"
LOGGER = logging.getLogger(__name__)


class DustViews:
    """1-4 views -> what Dust was trained on: RGBA over white, <= 512^2 pixels, sides multiple of 32."""

    @classmethod
    def INPUT_TYPES(cls):
        optional = {}
        for index in range(1, MAX_VIEWS + 1):
            if index > 1:
                optional[f"image_{index}"] = ("IMAGE",)
            optional[f"mask_{index}"] = ("MASK", {"tooltip": "Alpha of the view (Load Image's MASK): transparent pixels become white."})
        optional["preserve_resolution"] = ("BOOLEAN", {
            "default": False, "advanced": True,
            "tooltip": "Skip Dust's 512×512 pixel budget. Qwen's own resize still applies.",
        })
        return {"required": {"image_1": ("IMAGE",)}, "optional": optional}

    RETURN_TYPES = ("DUST_VIEWS", "IMAGE")
    RETURN_NAMES = ("views", "preview")
    FUNCTION = "prepare"
    CATEGORY = CATEGORY
    DESCRIPTION = "Prepares 1 to 4 views of one object for Dust Generate (white background, Qwen resize)."

    def prepare(self, image_1, image_2=None, image_3=None, image_4=None,
                mask_1=None, mask_2=None, mask_3=None, mask_4=None, preserve_resolution=False):
        prepared = []
        for image, mask in ((image_1, mask_1), (image_2, mask_2), (image_3, mask_3), (image_4, mask_4)):
            if image is None:
                continue
            for index in range(image.shape[0]):
                frame_mask = None
                if mask is not None:
                    frame_mask = mask[min(index, mask.shape[0] - 1)] if mask.ndim == 3 else mask
                image_rgba = views.tensor_to_rgba(image[index], frame_mask)
                prepared.append(views.prepare(image_rgba, preserve_resolution)[1])
        if not 1 <= len(prepared) <= MAX_VIEWS:
            raise ValueError(f"Dust takes 1 to {MAX_VIEWS} views, got {len(prepared)}")
        shapes = {tuple(view.shape) for view in prepared}
        preview = torch.cat(prepared) if len(shapes) == 1 else prepared[0]
        return (prepared, preview)


class DustGenerate:
    """Image views or a text description -> sand3d program with greedy or seeded decoding."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "Dust text encoder from Load CLIP (models/text_encoders)."}),
                "form": (list(FORMS), {"default": "parts", "tooltip": "parts: one part per object component; flat: a single body."}),
                "joints": ("BOOLEAN", {"default": False, "tooltip": "Ask for articulation joints between parts."}),
                "max_tokens": ("INT", {"default": engine.MAX_TOKENS, "min": 1, "max": engine.MAX_TOKENS}),
                "order_seed": ("STRING", {"default": "0", "tooltip": "Seeds the shuffle of the views, as in Sandflow's evaluations."}),
            },
            "optional": {
                "views": ("DUST_VIEWS",),
                "text": ("STRING", {"multiline": True, "default": "", "tooltip": "Text description, used only without views."}),
                "temperature": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "0 = greedy, deterministic (default). If the program does not execute, re-run with a higher temperature, step by step, up to 0.6; above 0.6 is not recommended.",
                }),
                "seed": ("INT", {
                    "default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True,
                    "tooltip": "Sampling seed, used only when temperature is above zero.",
                }),
                "largest_dimension": ("INT", {
                    "default": 0, "min": 0, "max": 0x7fffffff, "advanced": True,
                    "tooltip": "Longest side of the object's bounding box, in millimetres. 0 lets Dust choose. It can change the shape; a drawing with its own dimensions keeps its scale.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("program", "receipt")
    FUNCTION = "generate"
    CATEGORY = CATEGORY
    DESCRIPTION = "Generates a sand3d program from views or a text description with Dust."

    def tokens(self, clip, form, joints, order_seed, views=None, text="", largest_dimension=0):
        views = views or []
        if views and text.strip():
            raise ValueError("Give Dust Generate either views or a text description, not both")
        if not views and not text.strip():
            raise ValueError("Dust Generate needs views or a text description")
        head = header(form, joints, largest_dimension)
        tokens, prompt_text = engine.build_tokens(clip, order_seed, text, views, head)
        return tokens, prompt_text, head

    def generate(self, clip, form, joints, max_tokens, order_seed, views=None, text="", temperature=0.0, seed=0, largest_dimension=0):
        tokens, prompt_text, head = self.tokens(clip, form, joints, order_seed, views, text, largest_dimension)
        unsupported = unsupported_quantization(clip)
        warning = None
        if unsupported:
            fmt, filename = unsupported
            warning = (f"Dust Generate: this device cannot run {fmt} natively, so select "
                       f"{filename} in Load Dust (Load CLIP) to avoid errors or slower generation.")
            LOGGER.warning(warning)
        program, receipt = engine.generate(clip, tokens, prompt_text, head, max_tokens,
                                           temperature=temperature, seed=seed)
        if warning:
            receipt["warning"] = warning
        return (program, json.dumps(receipt))


NODE_CLASS_MAPPINGS = {"DustViews": DustViews, "DustGenerate": DustGenerate}
NODE_DISPLAY_NAME_MAPPINGS = {"DustViews": "Dust Views", "DustGenerate": "Dust Generate"}
