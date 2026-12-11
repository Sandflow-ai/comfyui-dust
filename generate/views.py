# Copyright Sandflow. Licensed under the Apache License, Version 2.0.
# `photo_size` / `resize_photo` and the white background from Sandflow's evaluation harness (Apache-2.0).
"""Views for Dust: RGBA over white, Qwen rounding capped at 512^2 pixels.

Everything runs on 8-bit PIL images, as the evaluation harness does, so a view loaded by ComfyUI
(float IMAGE + MASK) gives byte-identical pixels. `processor_resize` then applies the resize the
Qwen 3.5 processor would still do (min 256^2 pixels), which ComfyUI's own preprocessing skips.
"""
import math

import numpy as np
import torch
from PIL import Image

PHOTO_MAX_PIXELS = 512 * 512
# Qwen/Qwen3.5-* preprocessor_config.json: patch 16 x merge 2, shortest_edge / longest_edge pixels.
FACTOR = 32
MIN_PIXELS = 65536
MAX_PIXELS = 16777216


def photo_size(width, height):
    """Return (width, height), Qwen smart_resize with factor 32."""
    factor = 32
    if min(width, height) <= 0 or max(width, height) / min(width, height) > 200:
        raise ValueError("unsupported photo aspect ratio")
    w = max(factor, round(width / factor) * factor)
    h = max(factor, round(height / factor) * factor)
    if w * h > PHOTO_MAX_PIXELS:
        beta = math.sqrt(width * height / PHOTO_MAX_PIXELS)
        w = max(factor, math.floor(width / beta / factor) * factor)
        h = max(factor, math.floor(height / beta / factor) * factor)
    return w, h


def resize_photo(image):
    """PIL image -> PIL image at `photo_size`, LANCZOS, as the evaluation harness resizes photos."""
    return image.resize(photo_size(*image.size), Image.Resampling.LANCZOS)


def white_background(rgba):
    """PIL image with alpha -> PIL RGB, transparent pixels white."""
    rgba = rgba.convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    return rgb


def processor_size(height, width):
    """transformers' Qwen2-VL smart_resize with the Qwen 3.5 processor's pixel bounds."""
    h_bar = round(height / FACTOR) * FACTOR
    w_bar = round(width / FACTOR) * FACTOR
    if h_bar * w_bar > MAX_PIXELS:
        beta = math.sqrt((height * width) / MAX_PIXELS)
        h_bar = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w_bar = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif h_bar * w_bar < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h_bar = math.ceil(height * beta / FACTOR) * FACTOR
        w_bar = math.ceil(width * beta / FACTOR) * FACTOR
    return h_bar, w_bar


def processor_resize(pixels):
    """uint8 [3, H, W] -> uint8 [3, H', W'], resized as Qwen2VLImageProcessor does (torchvision bicubic)."""
    height, width = pixels.shape[-2:]
    size = processor_size(height, width)
    if size == (height, width):
        return pixels
    from torchvision.transforms.v2 import functional as tvF

    return tvF.resize(pixels, list(size), interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)


def tensor_to_rgba(image, mask=None):
    """ComfyUI IMAGE [H, W, C] in [0, 1] (+ MASK [H, W], 1 = transparent) -> 8-bit PIL RGBA."""
    rgb = image[..., :3].detach().float().cpu().mul(255).round().clamp(0, 255).to(torch.uint8).numpy()
    if image.shape[-1] == 4:
        alpha = image[..., 3]
    elif mask is not None and tuple(mask.shape[-2:]) == tuple(image.shape[:2]):
        alpha = 1.0 - mask.detach().float().cpu()
    else:
        alpha = None
    if alpha is None:
        return Image.fromarray(rgb, "RGB").convert("RGBA")
    alpha = alpha.detach().float().cpu().mul(255).round().clamp(0, 255).to(torch.uint8).numpy()
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


def prepare(rgba, preserve_resolution=False):
    """One view: PIL image -> (PIL RGB as the evaluation harness feeds vLLM, float IMAGE [1, H, W, 3] for ComfyUI)."""
    photo = white_background(rgba)
    if not preserve_resolution:
        photo = resize_photo(photo)
    pixels = torch.from_numpy(np.asarray(photo, dtype=np.uint8).copy()).permute(2, 0, 1)
    pixels = processor_resize(pixels)
    return photo, pixels.permute(1, 2, 0).unsqueeze(0).float().div(255)
