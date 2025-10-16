"""
Reusable inference utilities for Albatross_VLM in this repo.

This factors the core logic from run.py into two functions so we can
share it with a web UI (Streamlit/Gradio/etc.).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import os
import math
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


def get_default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(device: str, dtype: str = "auto"):
    if dtype == "float32":
        return torch.float32
    if dtype == "float16":
        return torch.float16
    # auto
    return torch.float32 if device == "mps" else torch.float32


def load_model(
    model_path: Optional[str] = None,
    device: Optional[str] = None,
    dtype: str = "auto",
    device_map: str = "none",
    mps_high_watermark: float = 0.0,
) -> Tuple[AutoProcessor, Qwen2VLForConditionalGeneration, str]:
    """
    Load the local Albatross_VLM (Qwen2-VL-2B) model and processor.

    Returns (processor, model, device).
    """
    # Default to this folder as model root
    if model_path is None:
        model_path = str(Path(__file__).parent)
    device = device or get_default_device()

    if device == "mps":
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = str(mps_high_watermark)

    load_dtype = resolve_dtype(device, dtype)

    processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype=load_dtype,
        device_map=("auto" if device_map == "auto" else None),
    )
    if device_map == "none":
        model.to(device)

    try:
        if device == "mps":
            model.config._attn_implementation = "eager"  # type: ignore[attr-defined]
    except Exception:
        pass

    return processor, model, device


def _cap_image_size(
    image: Image.Image,
    max_pixels: int = 2_000_000,
    max_vision_tokens: int = 4096,
    patch: int = 14,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Downscale image to meet pixel and vision-token caps to avoid OOM."""
    orig_w, orig_h = image.size
    target_w, target_h = orig_w, orig_h

    def patch_tokens(w, h):
        return math.ceil(w / patch) * math.ceil(h / patch)

    # Pixel cap
    orig_pixels = orig_w * orig_h
    if orig_pixels > max_pixels:
        scale = (max_pixels / float(orig_pixels)) ** 0.5
        target_w = max(1, int(target_w * scale))
        target_h = max(1, int(target_h * scale))

    # Vision token cap
    vtokens = patch_tokens(target_w, target_h)
    if vtokens > max_vision_tokens:
        scale = (max_vision_tokens / float(vtokens)) ** 0.5
        target_w = max(1, int(target_w * scale))
        target_h = max(1, int(target_h * scale))

    info = {
        "orig_size": (orig_w, orig_h),
        "new_size": (target_w, target_h),
        "max_pixels": max_pixels,
        "max_vision_tokens": max_vision_tokens,
    }

    if (target_w, target_h) != (orig_w, orig_h):
        image = image.resize((target_w, target_h), Image.BICUBIC)
    return image, info


def build_prompt(
    question: str,
    processor: AutoProcessor,
    template: str = "simple",
    system_prompt: str = "You are a helpful assistant.",
    use_manual_placeholders: bool = False,
) -> str:
    if use_manual_placeholders:
        if template == "qwen-chat":
            return (
                f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\n{question}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
        return f"<|vision_start|><|image_pad|><|vision_end|>\n{question}"

    if template == "qwen-chat":
        return (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    contents = [
        {"type": "image"},
        {"type": "text", "text": question},
    ]
    text = processor.apply_chat_template(contents, add_generation_prompt=True, tokenize=False)

    # Auto-fallback if placeholders not present
    if min(text.count("<|vision_start|>"), text.count("<|image_pad|>"), text.count("<|vision_end|>")) == 0:
        text = f"<|vision_start|><|image_pad|><|vision_end|>\n{question}"
    return text


def answer(
    processor: AutoProcessor,
    model: Qwen2VLForConditionalGeneration,
    device: str,
    image: Image.Image,
    question: str,
    *,
    mode: str = "greedy",
    max_new_tokens: int = 128,
    min_new_tokens: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.9,
    clip_logits: float = 50.0,
    template: str = "simple",
    system_prompt: str = "You are a helpful assistant.",
    manual_placeholders: bool = False,
    max_pixels: int = 2_000_000,
    max_vision_tokens: int = 4096,
) -> Dict[str, Any]:
    """Run a single image+question through the model and return a dict with the response and debug info."""
    # Resize caps
    image, resize_info = _cap_image_size(image, max_pixels=max_pixels, max_vision_tokens=max_vision_tokens)

    # Prompt
    text = build_prompt(
        question,
        processor,
        template=template,
        system_prompt=system_prompt,
        use_manual_placeholders=manual_placeholders,
    )

    # Tokenize
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            inputs[k] = v.to(device)

    # Generation args
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": min_new_tokens,
        "do_sample": mode != "greedy",
    }
    if mode != "greedy":
        gen_kwargs.update({"temperature": temperature, "top_p": top_p})

    class ClippingLogitsProcessor:
        def __init__(self, clip: float = 50.0):
            self.clip = float(clip)

        def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
            return scores.clamp_(-self.clip, self.clip)

    logits_processor = [ClippingLogitsProcessor(clip_logits)] if clip_logits and clip_logits > 0 else None

    with torch.no_grad():
        if logits_processor is not None:
            output = model.generate(**inputs, **gen_kwargs, logits_processor=logits_processor)
        else:
            output = model.generate(**inputs, **gen_kwargs)

    gen_tokens = output[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(gen_tokens, skip_special_tokens=True)[0]

    return {
        "response": response,
        "prompt_text": text,
        "resize": resize_info,
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "generated_tokens": int(gen_tokens.shape[1]),
    }
