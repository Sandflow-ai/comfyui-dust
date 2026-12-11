"""Hardware advice for the formats stored in Dust's comfy_quant layer metadata."""

import torch


def unsupported_quantization(clip):
    """Return the unsupported format label and a replacement filename, if applicable."""
    # ComfyUI's mixed-precision loader stores the decoded comfy_quant format on each layer.
    formats = {getattr(layer, "quant_format", None) for layer in clip.cond_stage_model.modules()}
    int8 = "int8_tensorwise" in formats
    w4a8 = "asym_w4a8_int8" in formats
    if not (int8 or w4a8):
        return None

    device = torch.device(clip.patcher.load_device)
    if device.type == "cuda" and torch.version.hip:
        # ROCm uses PyTorch's "cuda" device type but does not have NVIDIA SM versions.
        return None

    fallback = "dust-research-v1-2b_bf16.safetensors"
    label = "w4a8" if w4a8 else "int8"
    if device.type != "cuda":
        return label, fallback

    try:
        capability = torch.cuda.get_device_capability(device)
        if capability < (7, 5):
            return label, fallback
        if w4a8 and capability < (8, 0):
            memory_mib = torch.cuda.get_device_properties(device).total_memory // 1024**2
            # Allow for driver reservations on cards sold as 16 GB or 8 GB.
            if memory_mib >= 14_500:
                return label, "dust-research-v1-9b_int8_convrot.safetensors"
            if memory_mib >= 7680:
                return label, "dust-research-v1-4b_int8_convrot.safetensors"
            return label, fallback
    except (AssertionError, RuntimeError):
        # A failed hardware query should leave device handling to ComfyUI.
        return None
    return None
