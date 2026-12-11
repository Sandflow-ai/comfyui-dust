"""Dust generation nodes: from images, from a text, or from both, to a sand3d program.

Three pipelines, one per input. The Dust model is loaded with ComfyUI's own `Load CLIP` node.

    Load Image (1 to 4) -> Dust Views -> Dust Generate (Image)        -> program
    text --------------------------------> Dust Generate (Text)         -> program
    Load Image (1 to 4) -> Dust Views -+-> Dust Generate (Image + Text) -> program
    text ------------------------------+

All Generate nodes do the same three steps:
    1. build the prompt header (`form`, `joints`, size) with `header()`;
    2. turn the prompt into tokens with `engine.build_tokens()`;
    3. let Dust write the program with `engine.generate()`.
Only step 2 differs: the image node passes views, the text node passes a description, the image + text
node passes both. Image + text is experimental: Dust was not trained on prompts that combine them.

The node ids (`DustViews`, `DustGenerate`, `DustGenerateText`, `DustGenerateImageText`) are stored in
saved workflows: renaming one breaks every workflow that uses it.
"""
from __future__ import annotations

import json
import logging

import torch
from comfy_api.latest import IO

from .generate import engine, views
from .generate.compatibility import unsupported_quantization
from .generate.prompt import FORMS, MAX_VIEWS, header

CATEGORY = "Sandflow/Dust"
LOGGER = logging.getLogger(__name__)

# Socket type for the prepared views (a list of IMAGE tensors), so they only plug into the Dust Generate
# nodes that take views: (Image) and (Image + Text).
DustViewsType = IO.Custom("DUST_VIEWS")


# --- Dust Views -------------------------------------------------------------------------------------


class DustViews(IO.ComfyNode):
    """1 to 4 images of one object -> views ready for Dust (white background, at most 512×512)."""

    @classmethod
    def define_schema(cls) -> IO.Schema:
        inputs = []
        for index in range(1, MAX_VIEWS + 1):
            inputs.append(IO.Image.Input(f"image_{index}", optional=index > 1))
            inputs.append(IO.Mask.Input(
                f"mask_{index}", optional=True,
                tooltip="Alpha of the view (Load Image's MASK): transparent pixels become white."))
        inputs.append(IO.Boolean.Input(
            "preserve_resolution", default=False, optional=True, advanced=True,
            tooltip="Skip Dust's 512×512 pixel budget. Qwen's own resize still applies."))
        return IO.Schema(
            node_id="DustViews",
            display_name="Dust Views",
            category=CATEGORY,
            description="Prepares 1 to 4 views of one object for Dust Generate (Image).",
            inputs=inputs,
            outputs=[DustViewsType.Output(display_name="views"), IO.Image.Output(display_name="preview")],
        )

    @classmethod
    def execute(cls, image_1, image_2=None, image_3=None, image_4=None, mask_1=None, mask_2=None,
                mask_3=None, mask_4=None, preserve_resolution=False) -> IO.NodeOutput:
        """Prepare each frame of each connected image. A batch of N frames counts as N views."""
        prepared = []
        for image, mask in ((image_1, mask_1), (image_2, mask_2), (image_3, mask_3), (image_4, mask_4)):
            if image is not None:
                prepared += _prepare_frames(image, mask, preserve_resolution)
        if not 1 <= len(prepared) <= MAX_VIEWS:
            raise ValueError(f"Dust takes 1 to {MAX_VIEWS} views, got {len(prepared)}")
        return IO.NodeOutput(prepared, _preview(prepared))


def _prepare_frames(image: torch.Tensor, mask: torch.Tensor | None, preserve_resolution: bool) -> list[torch.Tensor]:
    """One prepared view per frame of an IMAGE batch [B, H, W, C]."""
    prepared = []
    for index in range(image.shape[0]):
        frame_mask = None
        if mask is not None:
            # One mask for the whole batch, or one mask per frame.
            frame_mask = mask[min(index, mask.shape[0] - 1)] if mask.ndim == 3 else mask
        rgba = views.tensor_to_rgba(image[index], frame_mask)
        prepared.append(views.prepare(rgba, preserve_resolution)[1])
    return prepared


def _preview(prepared: list[torch.Tensor]) -> torch.Tensor:
    """All views in one batch if they have the same size; otherwise only the first one."""
    if len({view.shape for view in prepared}) == 1:
        return torch.cat(prepared)
    return prepared[0]


# --- Inputs shared by the Dust Generate nodes ---------------------------------------------------------


def _model_inputs() -> list:
    """First inputs of a Generate node: the Dust model and the kind of program to write."""
    return [
        IO.Clip.Input("clip", tooltip="Dust model, from Load CLIP (models/text_encoders)."),
        IO.Combo.Input("form", options=list(FORMS), default="parts",
                       tooltip="parts: one part per object component; flat: a single body."),
        IO.Boolean.Input("joints", default=False, tooltip="Ask for articulation joints between parts."),
        IO.Int.Input("max_tokens", default=engine.MAX_TOKENS, min=1, max=engine.MAX_TOKENS),
    ]


def _sampling_inputs() -> list:
    """Last inputs of a Generate node: randomness and the object's size."""
    return [
        IO.Float.Input(
            "temperature", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
            tooltip=("0 = greedy, deterministic (default). If the program does not execute, re-run with "
                     "a higher temperature, step by step, up to 0.6; above 0.6 is not recommended.")),
        IO.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True,
                     optional=True, tooltip="Sampling seed, used only when temperature is above zero."),
        IO.Int.Input(
            "largest_dimension", default=0, min=0, max=0x7fffffff, optional=True, advanced=True,
            tooltip=("Longest side of the object's bounding box, in millimetres. 0 lets Dust choose. It can "
                     "change the shape; a drawing with its own dimensions keeps its scale.")),
    ]


def _generate_outputs() -> list:
    """Outputs of a Generate node: the program, and its receipt (tokens, time, speed) as JSON."""
    return [IO.String.Output(display_name="program"), IO.String.Output(display_name="receipt")]


def _write_program(clip, form, joints, largest_dimension, max_tokens, temperature, seed, *,
                   views: list, text: str, order_seed: str) -> IO.NodeOutput:
    """Steps 1 to 3 of the module docstring -> (program, receipt as JSON)."""
    head = header(form, joints, largest_dimension)
    tokens, prompt_text = engine.build_tokens(clip, order_seed, text, views, head)
    warning = _device_warning(clip)
    program, receipt = engine.generate(clip, tokens, prompt_text, head, max_tokens,
                                       temperature=temperature, seed=seed)
    if warning:
        receipt["warning"] = warning
    return IO.NodeOutput(program, json.dumps(receipt))


def _device_warning(clip) -> str | None:
    """A warning when the GPU cannot run this model file natively, with the file to pick instead."""
    unsupported = unsupported_quantization(clip)
    if not unsupported:
        return None
    fmt, filename = unsupported
    warning = (f"Dust Generate: this device cannot run {fmt} natively, so select {filename} "
               "in Load Dust (Load CLIP) to avoid errors or slower generation.")
    LOGGER.warning(warning)
    return warning


# --- Dust Generate (Image), (Text) and (Image + Text) ------------------------------------------------------


class DustGenerateImage(IO.ComfyNode):
    """Views from Dust Views -> sand3d program.

    Its id stays `DustGenerate` (the id of the node before the split), so older image workflows still open.
    """

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="DustGenerate",
            display_name="Dust Generate (Image)",
            category=CATEGORY,
            search_aliases=["dust", "image to 3d", "image to program", "sand3d"],
            description="Generates a sand3d program from 1 to 4 views of an object with Dust.",
            inputs=[
                *_model_inputs(),
                DustViewsType.Input("views", tooltip="1 to 4 views from Dust Views."),
                IO.String.Input("order_seed", default="0",
                                tooltip="Seeds the shuffle of the views, as in Sandflow's evaluations."),
                *_sampling_inputs(),
            ],
            outputs=_generate_outputs(),
        )

    @classmethod
    def execute(cls, clip, form, joints, max_tokens, views, order_seed, temperature=0.0, seed=0,
                largest_dimension=0) -> IO.NodeOutput:
        if not views:
            raise ValueError("Dust Generate (Image) needs 1 to 4 views from Dust Views")
        return _write_program(clip, form, joints, largest_dimension, max_tokens, temperature, seed,
                              views=views, text="", order_seed=order_seed)


class DustGenerateText(IO.ComfyNode):
    """A text description -> sand3d program."""

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="DustGenerateText",
            display_name="Dust Generate (Text)",
            category=CATEGORY,
            search_aliases=["dust", "text to 3d", "text to program", "sand3d"],
            description="Generates a sand3d program from a text description with Dust.",
            inputs=[
                *_model_inputs(),
                IO.String.Input("text", multiline=True, default="",
                                tooltip="Short English description of one object: its parts and shapes."),
                *_sampling_inputs(),
            ],
            outputs=_generate_outputs(),
        )

    @classmethod
    def execute(cls, clip, form, joints, max_tokens, text, temperature=0.0, seed=0,
                largest_dimension=0) -> IO.NodeOutput:
        if not text.strip():
            raise ValueError("Dust Generate (Text) needs a text description")
        # order_seed only shuffles views; a text has none, so any value gives the same prompt.
        return _write_program(clip, form, joints, largest_dimension, max_tokens, temperature, seed,
                              views=[], text=text, order_seed="0")


_EXPERIMENTAL_NOTE = "Experimental: Dust was trained on images or text, never both; quality is unknown."


class DustGenerateImageText(IO.ComfyNode):
    """Views from Dust Views and a text description, in the same prompt -> sand3d program.

    Experimental: Dust was trained on images or text, never both, so this prompt is out of its training format.
    """

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="DustGenerateImageText",
            display_name="Dust Generate (Image + Text)",
            category=CATEGORY,
            search_aliases=["dust", "image and text to 3d", "image text to program", "sand3d"],
            description=("Generates a sand3d program from 1 to 4 views of an object and a text description, "
                         f"given together in one prompt. {_EXPERIMENTAL_NOTE}"),
            inputs=[
                *_model_inputs(),
                DustViewsType.Input("views", tooltip="1 to 4 views from Dust Views."),
                IO.String.Input(
                    "text", multiline=True, default="",
                    tooltip=("Short English description of the object, placed after the views in the prompt. "
                             f"{_EXPERIMENTAL_NOTE}")),
                IO.String.Input("order_seed", default="0",
                                tooltip="Seeds the shuffle of the views, as in Sandflow's evaluations."),
                *_sampling_inputs(),
            ],
            outputs=_generate_outputs(),
        )

    @classmethod
    def execute(cls, clip, form, joints, max_tokens, views, text, order_seed, temperature=0.0, seed=0,
                largest_dimension=0) -> IO.NodeOutput:
        if not views:
            raise ValueError("Dust Generate (Image + Text) needs 1 to 4 views from Dust Views")
        if not text.strip():
            raise ValueError("Dust Generate (Image + Text) needs a text description; "
                             "without one, use Dust Generate (Image)")
        return _write_program(clip, form, joints, largest_dimension, max_tokens, temperature, seed,
                              views=views, text=text, order_seed=order_seed)


NODE_CLASS_MAPPINGS = {
    "DustViews": DustViews,
    "DustGenerate": DustGenerateImage,
    "DustGenerateText": DustGenerateText,
    "DustGenerateImageText": DustGenerateImageText,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DustViews": "Dust Views",
    "DustGenerate": "Dust Generate (Image)",
    "DustGenerateText": "Dust Generate (Text)",
    "DustGenerateImageText": "Dust Generate (Image + Text)",
}
