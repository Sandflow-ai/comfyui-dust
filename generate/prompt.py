# Copyright Sandflow. Licensed under the Apache License, Version 2.0.
# From Sandflow's evaluation harness (Apache-2.0): `prompt`, `VISION`, `SYSTEM`, `HEADER` unchanged;
# `header()` added for the node's widgets.
"""The prompt format of the dust-research-v1 model card."""
import json
import math
import random

VISION = "<|vision_start|><|image_pad|><|vision_end|>"
SYSTEM = "<|im_start|>system\nYou are a Sandflow 3D model.<|im_end|>\n"
HEADER = {"task": "generate", "lang": "sand3d", "version": "1.x.x", "form": "parts", "joints": False}
FORMS = ("parts", "flat")
MAX_VIEWS = 4


def header(form="parts", joints=False, largest_dimension=0, dimensions=(0, 0, 0)):
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}, not {form!r}")
    head = {**HEADER, "form": form, "joints": bool(joints)}
    if any(dimensions):
        if largest_dimension:
            raise ValueError("Choose either largest_dimension or the three bounding box dimensions")
        if len(dimensions) != 3 or not all(math.isfinite(side) and side > 0 for side in dimensions):
            raise ValueError("Set bbox_width, bbox_depth and bbox_height to positive lengths in mm")
        # Dust uses millimetres, Z up, with integer coordinates written without a decimal point.
        half = [int(side / 2) if side % 2 == 0 else side / 2 for side in dimensions]
        head["bbox"] = {"min": [-n for n in half], "max": half}
    elif largest_dimension:
        head["largest_dimension"] = largest_dimension
    return head


def prompt(item, description, paths, head):
    order = list(range(len(paths)))
    random.Random(item).shuffle(order)
    user = json.dumps(head, separators=(",", ":"), ensure_ascii=False)
    if paths:
        user += "\n\n" + "\n".join(VISION for _ in paths)
    elif description:
        user += "\n\n" + description.strip()
    parts = (SYSTEM, f"<|im_start|>user\n{user}<|im_end|>\n", "<|im_start|>assistant\n")
    return parts, [paths[index] for index in order]
