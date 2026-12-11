"""Exact Dust prompt -> ComfyUI tokens -> decoding on ComfyUI's native Qwen 3.5.

The model is whatever ComfyUI's own loader built (`CLIPLoader` / `comfy.sd.load_clip`); nothing
here re-implements it. Text is tokenized chunk by chunk with the tokenizer ComfyUI ships for
Qwen 3.5, as Sandflow's evaluation harness does, and handed to `CLIP.generate` as ready-made tokens: ComfyUI's
prompt parser (weights in parentheses, `embedding:` names, `\\(` escapes) never touches it.
"""
import hashlib
from time import monotonic

from .prompt import prompt, prompt_with_text

IMAGE_PAD = "<|image_pad|>"
MAX_TOKENS = 32768
MERGE = 2


def text_encoder(clip):
    """(ComfyUI Qwen 3.5 module, HF tokenizer, token-dict key) of a CLIP from ComfyUI's loader."""
    import comfy.text_encoders.qwen35 as qwen35

    outer = getattr(clip, "cond_stage_model", None)
    inner = getattr(outer, getattr(outer, "clip", ""), None)
    model = getattr(inner, "transformer", None)
    if not isinstance(model, qwen35.Qwen35):
        raise ValueError("Dust Generate needs a Dust text encoder (Qwen 3.5) loaded with Load CLIP")
    wrapper = clip.tokenizer
    tokenizer = getattr(wrapper, wrapper.clip).tokenizer
    return model, tokenizer, wrapper.clip_name


def build_tokens(clip, item, description, views, head):
    """Tokens in ComfyUI's format, plus the prompt text, as the evaluation harness's `prompt()` lays them out.

    `views` are float IMAGE tensors [1, H, W, 3] already prepared (`views.prepare`); their order is
    shuffled with `random.Random(item)`, like the benchmark paths. Views and a description together use
    the experimental `prompt_with_text()`; anything else uses the harness's `prompt()` unchanged.
    """
    _, tokenizer, key = text_encoder(clip)
    chunks, ordered = prompt_chunks(item, description, list(views), head)
    pad = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
    pending = list(ordered)
    row = []
    for chunk in chunks:
        for token in tokenizer.encode(chunk, add_special_tokens=False):
            if token == pad:
                row.append(({"type": "image", "data": pending.pop(0), "original_type": "image"}, 1.0))
            else:
                row.append((token, 1.0))
    if pending:
        raise ValueError("more views than image placeholders in the prompt")
    return {key: [row]}, "".join(chunks)


def prompt_chunks(item, description, views, head):
    """(prompt chunks, shuffled views): `prompt_with_text()` when both views and a description are given,
    otherwise the harness's `prompt()`, so image-only and text-only prompts stay exactly as evaluated."""
    if views and description.strip():
        return prompt_with_text(item, description, views, head)
    return prompt(item, description, views, head)


def fed_token_ids(clip, tokens):
    """Token ids the model is fed: each image entry becomes its run of <|image_pad|>, sized by
    ComfyUI's own Qwen 3.5 image preprocessing (the call `Qwen35.preprocess_embed` makes)."""
    import comfy.text_encoders.qwen_vl as qwen_vl

    _, tokenizer, _ = text_encoder(clip)
    pad = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
    ids = []
    for token, *_ in next(iter(tokens.values()))[0]:
        if isinstance(token, dict):
            _, grid = qwen_vl.process_qwen2vl_images(token["data"], patch_size=16, image_mean=[0.5] * 3, image_std=[0.5] * 3)
            ids += [pad] * (int(grid.prod()) // MERGE ** 2)
        else:
            ids.append(int(token))
    return ids


def generate(clip, tokens, text, head, max_tokens=MAX_TOKENS, capture=False, *, temperature=0.0, seed=0):
    """Decode up to `max_tokens` with the checkpoint's stop tokens -> (program, receipt)."""
    from comfy.text_encoders.token_stream import stream_generated_tokens

    model, tokenizer, _ = text_encoder(clip)
    stops = set(model.model.config.stop_tokens)
    first = []

    def on_token(ids):
        if not first:
            first.append(monotonic())

    do_sample = temperature > 0.0
    start = monotonic()
    with stream_generated_tokens(on_token):
        ids = clip.generate(tokens, do_sample=do_sample, max_length=max_tokens,
                            temperature=temperature if do_sample else 1.0, top_k=0, top_p=1.0,
                            min_p=0.0, repetition_penalty=1.0, seed=seed if do_sample else 0,
                            presence_penalty=0.0, mtp=False)
    end = monotonic()
    ids = [int(token) for token in ids]
    finish = "stop" if ids and ids[-1] in stops else "length"
    body = ids[:-1] if finish == "stop" else ids
    program = tokenizer.decode(body, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    prefill = (first[0] if first else end) - start
    decode = end - (first[0] if first else end)
    fed = fed_token_ids(clip, tokens)
    receipt = dict(header=head, prompt_sha256=hashlib.sha256(text.encode()).hexdigest(), input_tokens=len(fed),
                   output_tokens=len(ids), temperature=temperature, seed=seed if do_sample else None,
                   finish=finish, latency_s=end - start, prefill_s=prefill,
                   decode_tok_s=(len(ids) - 1) / decode if decode > 0 and len(ids) > 1 else None,
                   stop_reason=ids[-1] if finish == "stop" else None)
    if capture:
        receipt.update(prompt_token_ids=fed, output_token_ids=ids)
    return program, receipt
