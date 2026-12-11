# Copyright Sandflow. Licensed under the Apache License, Version 2.0.
# Vendored from Sandflow-ai/sandflow-evals @ ad5bd2e, sandflow_evals/models/hf.py (`prompt`,
# `VISION`, `SYSTEM`, `HEADER`), unchanged except `header()`, added for the node's widgets.
"""The prompt format of the dust-research-v1 model card, as sandflow-evals builds it."""
import json
import random

VISION = "<|vision_start|><|image_pad|><|vision_end|>"
SYSTEM = "<|im_start|>system\nYou are a Sandflow 3D model.<|im_end|>\n"
HEADER = {"task": "generate", "lang": "sand3d", "version": "1.x.x", "form": "parts", "joints": False}
FORMS = ("parts", "flat")
MAX_VIEWS = 4


def header(form="parts", joints=False, largest_dimension=0):
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}, not {form!r}")
    head = {**HEADER, "form": form, "joints": bool(joints)}
    if largest_dimension:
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
