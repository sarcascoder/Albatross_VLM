from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from PIL import Image
import torch
import os
import argparse
from pathlib import Path
from typing import Optional
try:
    from transformers import LogitsProcessor, LogitsProcessorList
except Exception:  # fallback types if not available
    LogitsProcessor = object  # type: ignore
    class LogitsProcessorList(list):
        pass

# ✅ Path to your local model (default to current folder). Override with --model-path if needed.
default_model_path = str(Path(__file__).parent)
model_path = os.environ.get("MODEL_PATH", default_model_path)

def parse_args():
    parser = argparse.ArgumentParser(description="Albatross_VLM local run: ask about an image.")
    parser.add_argument("--image", "-i", type=str, default="Plinth-Casting-at-100Pillars-Project.jpg", help="Path to an image file")
    parser.add_argument("--question", "-q", type=str, default=os.environ.get("QUESTION", "Describe this image."), help="Question/prompt about the image")
    parser.add_argument("--mode", "-m", choices=["greedy", "sample"], default=os.environ.get("GEN_MODE", "sample"), help="Decoding mode")
    parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("MAX_NEW_TOKENS", 128)), help="Max new tokens to generate")
    parser.add_argument("--min-new-tokens", type=int, default=int(os.environ.get("MIN_NEW_TOKENS", 8)), help="Min new tokens to generate")
    parser.add_argument("--temp", type=float, default=float(os.environ.get("TEMP", 0.7)), help="Sampling temperature (when mode=sample)")
    parser.add_argument("--top-p", type=float, default=float(os.environ.get("TOP_P", 0.9)), help="Top-p nucleus sampling (when mode=sample)")
    parser.add_argument("--device", type=str, default=os.environ.get("DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu"), help="Device to use: mps or cpu")
    parser.add_argument("--max-pixels", type=int, default=int(os.environ.get("MAX_PIXELS", 2_000_000)), help="Auto-resize image so width*height <= max_pixels (helps avoid OOM on MPS/CPU)")
    parser.add_argument("--max-vision-tokens", type=int, default=int(os.environ.get("MAX_VTOKENS", 4096)), help="Auto-resize so number of vision patches (ceil(w/14)*ceil(h/14)) <= this value")
    parser.add_argument("--mps-high-watermark", type=float, default=float(os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO", 0.0)), help="Set PYTORCH_MPS_HIGH_WATERMARK_RATIO for MPS (0.0 disables the cap; use with care)")
    parser.add_argument("--template", choices=["simple", "qwen-chat"], default=os.environ.get("TEMPLATE", "simple"), help="Prompt template style")
    parser.add_argument("--system", type=str, default=os.environ.get("SYSTEM_PROMPT", "You are a helpful assistant."), help="System prompt when using qwen-chat template")
    parser.add_argument("--dtype", choices=["auto", "float16", "float32"], default=os.environ.get("DTYPE", "auto"), help="Model dtype. On MPS, float32 is more stable; float16 is faster but may be unstable.")
    parser.add_argument("--clip-logits", type=float, default=float(os.environ.get("CLIP_LOGITS", 50.0)), help="Clip logits to [-clip, clip] to avoid NaN/Inf during sampling")
    parser.add_argument("--device-map", choices=["none", "auto"], default=os.environ.get("DEVICE_MAP", "none"), help="Use accelerate device mapping (auto) or place manually (none)")
    parser.add_argument("--manual-placeholders", action="store_true", help="Force manual insertion of vision placeholders")
    parser.add_argument("--quiet", action="store_true", help="Suppress prompt debugging output")
    return parser.parse_args()

args = parse_args()

# Pick a device (prefer MPS on Apple Silicon)
device = args.device

# Resolve dtype based on device and user preference
if args.dtype == "float32":
    load_dtype = torch.float32
elif args.dtype == "float16":
    load_dtype = torch.float16
else:
    # auto: choose stable defaults
    load_dtype = torch.float32 if device == "mps" else torch.float32

# For MPS, optionally set high watermark before allocating tensors
if device == "mps":
    os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = str(args.mps_high_watermark)

print("🔹 Loading model and processor...")
processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_path,
    dtype=load_dtype,
    device_map=("auto" if args.device_map == "auto" else None),
)
if args.device_map == "none":
    # Only move the model manually when not using accelerate hooks
    model.to(device)

# Prefer eager attention on MPS to avoid large SDPA buffers
try:
    if device == "mps":
        # Some transformers versions expose this as a private setting
        model.config._attn_implementation = "eager"
except Exception:
    pass

# ✅ Load image
image_path = args.image
if not Path(image_path).exists():
    raise FileNotFoundError(f"Image not found: {image_path}")
image = Image.open(image_path).convert("RGB")

# ✅ Downscale large images (pixel cap and patch/vision-token cap) to avoid excessive memory
orig_w, orig_h = image.size
orig_pixels = orig_w * orig_h
max_pixels = args.max_pixels

# Helper to compute patch tokens (ceil by patch size)
patch = 14
def patch_tokens(w, h):
    import math
    return math.ceil(w / patch) * math.ceil(h / patch)

target_w, target_h = orig_w, orig_h

# Pixel-based cap
if orig_pixels > max_pixels:
    scale = (max_pixels / float(orig_pixels)) ** 0.5
    target_w = max(1, int(target_w * scale))
    target_h = max(1, int(target_h * scale))

# Patch/token-based cap
vtokens = patch_tokens(target_w, target_h)
if vtokens > args.max_vision_tokens:
    scale = (args.max_vision_tokens / float(vtokens)) ** 0.5
    target_w = max(1, int(target_w * scale))
    target_h = max(1, int(target_h * scale))

if (target_w, target_h) != (orig_w, orig_h):
    image = image.resize((target_w, target_h), Image.BICUBIC)
    if not args.quiet:
        print(f"[info] Resized image from {orig_w}x{orig_h} to {target_w}x{target_h} (px cap={max_pixels:,}, vtokens cap={args.max_vision_tokens}).")

# ✅ Build prompt with two modes:
# 1) Default: use chat_template from tokenizer_config.json with a flat content list
# 2) Manual: explicitly insert vision placeholders to verify behavior
question = args.question
use_manual = args.manual_placeholders

if use_manual:
    # Manual template string with explicit vision placeholders
    if args.template == "qwen-chat":
        text = (
            f"<|im_start|>system\n{args.system}<|im_end|>\n"
            f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    else:
        text = f"<|vision_start|><|image_pad|><|vision_end|>\n{question}"
else:
    if args.template == "qwen-chat":
        # Build a role-based conversation explicitly (bypassing minimal chat_template limitations)
        text = (
            f"<|im_start|>system\n{args.system}<|im_end|>\n"
            f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    else:
        contents = [
            {"type": "image"},
            {"type": "text", "text": question},
        ]
        # Note: tokenize=False here only for debugging/printing below; processor() will tokenize later.
        text = processor.apply_chat_template(contents, add_generation_prompt=True, tokenize=False)

if not args.quiet:
    # 🔎 Debug: show the exact text fed to the tokenizer and count placeholders
    print("\n--- Prompt Debug ---")
    print(text)
    print(
        "Placeholders counts:",
        "vision_start=", text.count("<|vision_start|>"),
        "image_pad=", text.count("<|image_pad|>"),
        "vision_end=", text.count("<|vision_end|>"),
    )
    print("--- End Prompt Debug ---\n")

# 🚧 Auto-fallback: if no placeholders were inserted by the template, switch to manual
if not use_manual and args.template != "qwen-chat":
    vs = text.count("<|vision_start|>")
    ip = text.count("<|image_pad|>")
    ve = text.count("<|vision_end|>")
    if min(vs, ip, ve) == 0:
        print("[warn] No vision placeholders found in templated prompt. Falling back to manual placeholders.")
        text = f"<|vision_start|><|image_pad|><|vision_end|>\n{question}"
        # Show fallback prompt
        if not args.quiet:
            print("\n--- Fallback Prompt Debug ---")
            print(text)
            print(
                "Placeholders counts:",
                "vision_start=", text.count("<|vision_start|>"),
                "image_pad=", text.count("<|image_pad|>"),
                "vision_end=", text.count("<|vision_end|>"),
            )
            print("--- End Fallback Prompt Debug ---\n")

# ✅ Build inputs ensuring images align with placeholders in `text`
inputs = processor(text=[text], images=[image], return_tensors="pt")

# Move tensors to the selected device
for k, v in inputs.items():
    if isinstance(v, torch.Tensor):
        inputs[k] = v.to(device)

print("🔹 Generating response...")
greedy = args.mode == "greedy"
with torch.no_grad():
    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "min_new_tokens": args.min_new_tokens,
    }
    if greedy:
        # Deterministic output (often better for yes/no or short factual answers)
        gen_kwargs["do_sample"] = False
        # Some HF versions don't accept None for temperature/top_p; omit them entirely when greedy
    else:
        # Sampling: more diverse outputs
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = args.temp
        gen_kwargs["top_p"] = args.top_p

    # Logits clipping to prevent NaN/Inf in softmax during sampling
    class ClippingLogitsProcessor:
        def __init__(self, clip: float = 50.0):
            self.clip = float(clip)
        def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            return scores.clamp_(-self.clip, self.clip)

    logits_processor = [ClippingLogitsProcessor(args.clip_logits)] if args.clip_logits and args.clip_logits > 0 else None

    try:
        if logits_processor is not None:
            output = model.generate(**inputs, **gen_kwargs, logits_processor=logits_processor)
        else:
            output = model.generate(**inputs, **gen_kwargs)
    except RuntimeError as e:
        msg = str(e)
        if "MPS backend out of memory" in msg or "Invalid buffer size" in msg:
            print("\n[error] Detected MPS memory issue during attention.")
            print("Suggestions:")
            print(" - Reduce --max-vision-tokens (e.g., 2048 or 1536)")
            print(" - Reduce --max-pixels (e.g., 800000)")
            print(" - Try --mode greedy for shorter sequences (already using greedy)")
            print(" - As a last resort, run on CPU: --device cpu (slower but robust)")
        raise

# Only decode the newly generated tokens (drop the prompt portion)
gen_tokens = output[:, inputs["input_ids"].shape[1]:]
print(f"Prompt tokens: {inputs['input_ids'].shape[1]}, generated tokens: {gen_tokens.shape[1]}")
response = processor.batch_decode(gen_tokens, skip_special_tokens=True)[0]
print("\n🧠 Model response:\n", response)
