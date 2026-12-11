"""Dust generation nodes: view preparation, then image or text -> sand3d program.

Load the Dust file (`dust-research-v1-*.safetensors`, in `models/text_encoders/`) with ComfyUI's own
`Load CLIP` node (any type), then build one of the two pipelines:

    Load Image (x1-4) -> Dust Views -> Dust Generate (Image) -> program (STRING)
    text --------------------------> Dust Generate (Text)  -> program (STRING)

Each Dust Generate node builds the exact prompt of the model card (system line, JSON header with
`form` / `joints`, then one vision block per view or the text description) and decodes with the
checkpoint's stop tokens, on ComfyUI's native Qwen 3.5 implementation.

The node ids (`DustViews`, `DustGenerate`, `DustGenerateText`) are what saved workflows store: renaming
one breaks every workflow that uses it.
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

# The prepared views travel between Dust Views and Dust Generate (Image) as a list of float IMAGE
# tensors [1, H, W, 3]; a dedicated socket type keeps them from being plugged anywhere else.
DustViewsType = IO.Custom("DUST_VIEWS")

# `order_seed` of the text pipeline: the shuffle it seeds only reorders views, and a text has none.
NO_VIEWS_ORDER_SEED = "0"


class DustViews(IO.ComfyNode):
    """1-4 views of one object -> Dust's input: RGBA over white, <= 512^2 pixels, sides multiple of 32."""

    @classmethod
    def define_schema(cls) -> IO.Schema:
        """Declare one required image, three optional ones, a mask per image and the resolution switch."""
        inputs = [IO.Image.Input("image_1")]
        for index in range(1, MAX_VIEWS + 1):
            if index > 1:
                inputs.append(IO.Image.Input(f"image_{index}", optional=True))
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
            description="Prepares 1 to 4 views of one object for Dust Generate (Image): white background, Qwen resize.",
            inputs=inputs,
            outputs=[DustViewsType.Output(display_name="views"), IO.Image.Output(display_name="preview")],
        )

    @classmethod
    def execute(cls, image_1, image_2=None, image_3=None, image_4=None, mask_1=None, mask_2=None,
                mask_3=None, mask_4=None, preserve_resolution=False) -> IO.NodeOutput:
        """Prepare every frame of every connected image; a batch of N frames counts as N views."""
        pairs = ((image_1, mask_1), (image_2, mask_2), (image_3, mask_3), (image_4, mask_4))
        prepared = [view for image, mask in pairs if image is not None
                    for view in _prepare_batch(image, mask, preserve_resolution)]
        if not 1 <= len(prepared) <= MAX_VIEWS:
            raise ValueError(f"Dust takes 1 to {MAX_VIEWS} views, got {len(prepared)}")
        return IO.NodeOutput(prepared, _preview(prepared))


def _prepare_batch(image: torch.Tensor, mask: torch.Tensor | None, preserve_resolution: bool) -> list[torch.Tensor]:
    """IMAGE batch [B, H, W, C] (+ MASK [B, H, W] or [H, W]) -> one prepared view per frame."""
    prepared = []
    for index in range(image.shape[0]):
        frame_mask = None
        if mask is not None:
            # A single mask applies to every frame; a batch of masks pairs up frame by frame.
            frame_mask = mask[min(index, mask.shape[0] - 1)] if mask.ndim == 3 else mask
        rgba = views.tensor_to_rgba(image[index], frame_mask)
        prepared.append(views.prepare(rgba, preserve_resolution)[1])
    return prepared


def _preview(prepared: list[torch.Tensor]) -> torch.Tensor:
    """All views as one IMAGE batch when they share a size; otherwise the first view alone."""
    if len({tuple(view.shape) for view in prepared}) == 1:
        return torch.cat(prepared)
    return prepared[0]


class _DustGenerateBase(IO.ComfyNode):
    """What both Dust Generate nodes share: the model and decoding widgets, and the decoding itself.

    A subclass declares its own inputs in `source_inputs` (views or text) and its schema identity in
    `define_schema`; `_shared_head` and `_shared_tail` place the common widgets around them, in the
    order saved workflows store their values.
    """

    @staticmethod
    def _shared_head() -> list:
        """Inputs that come before the source: the Dust model and the program's shape."""
        return [
            IO.Clip.Input("clip", tooltip="Dust text encoder from Load CLIP (models/text_encoders)."),
            IO.Combo.Input("form", options=list(FORMS), default="parts",
                           tooltip="parts: one part per object component; flat: a single body."),
            IO.Boolean.Input("joints", default=False, tooltip="Ask for articulation joints between parts."),
            IO.Int.Input("max_tokens", default=engine.MAX_TOKENS, min=1, max=engine.MAX_TOKENS),
        ]

    @staticmethod
    def _shared_tail() -> list:
        """Inputs that come after the source: sampling and the object's size."""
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

    @staticmethod
    def _outputs() -> list:
        """The program, and the receipt of its generation (tokens, time, speed) as JSON."""
        return [IO.String.Output(display_name="program"), IO.String.Output(display_name="receipt")]

    @classmethod
    def _decode(cls, clip, tokens: dict, prompt_text: str, head: dict, max_tokens: int,
                temperature: float, seed: int) -> IO.NodeOutput:
        """Run Dust on ready-made tokens -> (program, receipt JSON), warning when the file does not suit the device."""
        warning = _device_warning(clip)
        program, receipt = engine.generate(clip, tokens, prompt_text, head, max_tokens,
                                           temperature=temperature, seed=seed)
        if warning:
            receipt["warning"] = warning
        return IO.NodeOutput(program, json.dumps(receipt))


def _device_warning(clip) -> str | None:
    """A warning to log and put in the receipt when this device cannot run the file's quantization natively."""
    unsupported = unsupported_quantization(clip)
    if not unsupported:
        return None
    fmt, filename = unsupported
    warning = (f"Dust Generate: this device cannot run {fmt} natively, so select {filename} "
               "in Load Dust (Load CLIP) to avoid errors or slower generation.")
    LOGGER.warning(warning)
    return warning


class DustGenerateImage(_DustGenerateBase):
    """1-4 prepared views -> sand3d program, with greedy or seeded decoding.

    Its node id stays `DustGenerate`, the id of the former single node, so image workflows saved
    before the split still open.
    """

    @classmethod
    def define_schema(cls) -> IO.Schema:
        """Shared widgets around the views and the seed of their shuffle."""
        return IO.Schema(
            node_id="DustGenerate",
            display_name="Dust Generate (Image)",
            category=CATEGORY,
            search_aliases=["dust", "image to 3d", "image to program", "sand3d"],
            description="Generates a sand3d program from 1 to 4 views of an object with Dust.",
            inputs=[
                *cls._shared_head(),
                DustViewsType.Input("views", tooltip="1 to 4 views from Dust Views."),
                IO.String.Input("order_seed", default="0",
                                tooltip="Seeds the shuffle of the views, as in Sandflow's evaluations."),
                *cls._shared_tail(),
            ],
            outputs=cls._outputs(),
        )

    @classmethod
    def execute(cls, clip, form, joints, max_tokens, views, order_seed, temperature=0.0, seed=0,
                largest_dimension=0) -> IO.NodeOutput:
        """Build the vision prompt from the views, then decode."""
        if not views:
            raise ValueError("Dust Generate (Image) needs 1 to 4 views from Dust Views")
        head = header(form, joints, largest_dimension)
        tokens, prompt_text = engine.build_tokens(clip, order_seed, "", views, head)
        return cls._decode(clip, tokens, prompt_text, head, max_tokens, temperature, seed)


class DustGenerateText(_DustGenerateBase):
    """A text description -> sand3d program, with greedy or seeded decoding."""

    @classmethod
    def define_schema(cls) -> IO.Schema:
        """Shared widgets around the description."""
        return IO.Schema(
            node_id="DustGenerateText",
            display_name="Dust Generate (Text)",
            category=CATEGORY,
            search_aliases=["dust", "text to 3d", "text to program", "sand3d"],
            description="Generates a sand3d program from a text description with Dust.",
            inputs=[
                *cls._shared_head(),
                IO.String.Input("text", multiline=True, default="",
                                tooltip="Short English description of one object: its parts and shapes."),
                *cls._shared_tail(),
            ],
            outputs=cls._outputs(),
        )

    @classmethod
    def execute(cls, clip, form, joints, max_tokens, text, temperature=0.0, seed=0,
                largest_dimension=0) -> IO.NodeOutput:
        """Build the text prompt from the description, then decode."""
        if not text.strip():
            raise ValueError("Dust Generate (Text) needs a text description")
        head = header(form, joints, largest_dimension)
        tokens, prompt_text = engine.build_tokens(clip, NO_VIEWS_ORDER_SEED, text, [], head)
        return cls._decode(clip, tokens, prompt_text, head, max_tokens, temperature, seed)


NODES = (DustViews, DustGenerateImage, DustGenerateText)
NODE_CLASS_MAPPINGS = {node.define_schema().node_id: node for node in NODES}
NODE_DISPLAY_NAME_MAPPINGS = {node.define_schema().node_id: node.define_schema().display_name for node in NODES}
