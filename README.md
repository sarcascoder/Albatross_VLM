---
license: apache-2.0
language:
- en
pipeline_tag: image-text-to-text
tags:
- multimodal
library_name: transformers
---

# Albatross_VLM (based on Qwen2-VL-2B)

## Introduction

We're excited to unveil **Qwen2-VL**, the latest iteration of our Qwen-VL model, representing nearly a year of innovation.

> [!Important]
> This is the base pretrained model of Qwen2-VL-2B without instruction tuning.


### What’s New in Qwen2-VL?

#### Key Enhancements:

* **SoTA understanding of images of various resolution & ratio**: Qwen2-VL achieves state-of-the-art performance on visual understanding benchmarks, including MathVista, DocVQA, RealWorldQA, MTVQA, etc.
* **Understanding videos of 20min+**: Qwen2-VL can understand videos over 20 minutes for high-quality video-based question answering, dialog, content creation, etc.
* **Agent that can operate your mobiles, robots, etc.**: with the abilities of complex reasoning and decision making, Qwen2-VL can be integrated with devices like mobile phones, robots, etc., for automatic operation based on visual environment and text instructions.
* **Multilingual Support**: to serve global users, besides English and Chinese, Qwen2-VL now supports the understanding of texts in different languages inside images, including most European languages, Japanese, Korean, Arabic, Vietnamese, etc.

#### Model Architecture Updates:

* **Naive Dynamic Resolution**: Unlike before, Qwen2-VL can handle arbitrary image resolutions, mapping them into a dynamic number of visual tokens, offering a more human-like visual processing experience.

<p align="center">
    <img src="https://qianwen-res.oss-accelerate-overseas.aliyuncs.com/Qwen2-VL/qwen2_vl.jpg" width="80%"/>
<p>

* **Multimodal Rotary Position Embedding (M-ROPE)**: Decomposes positional embedding into parts to capture 1D textual, 2D visual, and 3D video positional information, enhancing its multimodal processing capabilities.

<p align="center">
    <img src="http://qianwen-res.oss-accelerate-overseas.aliyuncs.com/Qwen2-VL/mrope.png" width="80%"/>
<p>

We have three models with 2, 7 and 72 billion parameters. 

This repo runs a local copy of a 2B vision-language model under the project name **Albatross_VLM**.

Note: the underlying open-source model and processor are from the Qwen2-VL-2B release. Class and configuration names required by the Transformers library (e.g., `Qwen2VLForConditionalGeneration`) remain unchanged to ensure compatibility. Only user-facing names in this repo refer to the project as “Albatross_VLM”.


For more information, visit our [Blog](https://qwenlm.github.io/blog/qwen2-vl/) and [GitHub](https://github.com/QwenLM/Qwen2-VL).

## Requirements

The code of Qwen2-VL has been in the latest Hugging Face `transformers` and we advise you to install the latest version with command `pip install -U transformers`, or you might encounter the following error:

```
KeyError: 'qwen2_vl'
```

## Getting started

This repository does not include model weights or certain Hugging Face artifacts in Git to keep the repo lean and avoid distributing third‑party binaries. Please download them locally before running.

### 1) Create a model folder and download from Hugging Face

- Model card: Qwen2-VL-2B (Hugging Face)
- Place the following files in the project root (same folder as `app.py`) or set an environment variable `MODEL_PATH` to the directory where these files live:

Required files (typical HF layout):
- `config.json`
```

## Attribution

This project, Albatross_VLM, uses the open-source Qwen2-VL-2B model and associated processor/tokenizer artifacts for inference. All model class and configuration identifiers (e.g., `Qwen2VLForConditionalGeneration`) are retained to ensure compatibility with the Hugging Face Transformers library. Please refer to the upstream Qwen2-VL license and documentation for model terms.
- `generation_config.json`
- `preprocessor_config.json`
- `tokenizer_config.json`
- `merges.txt`
- `vocab.json`
- `chat_template.json` (if provided by the model)
- One of the weight formats, e.g.:
  - `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors`, and `model.safetensors.index.json`
  - or `pytorch_model*.bin`

Note: `tokenizer.json` is ignored by default in this repo to reduce size; `vocab.json` + `merges.txt` are sufficient for most BPE tokenizers. If your setup requires `tokenizer.json`, place it alongside the above files locally.

### 2) Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3) Run the Streamlit app

If your model files are in the project folder (default):

```bash
streamlit run app.py
```

If your model files are elsewhere, set `MODEL_PATH`:

```bash
export MODEL_PATH=/absolute/path/to/Qwen2-VL-model
streamlit run app.py
```

### 4) CLI usage

```bash
python run.py --image path/to/image.jpg --question "Describe this image"  \
  --mode greedy --max-new-tokens 128 --max-pixels 2000000 --max-vision-tokens 4096
```

## Minimum system requirements

Because this is a 2B parameter vision-language model and image processing can be memory-intensive, expect the following minimums:

- CPU: Modern 4+ core CPU; Apple Silicon M1/M2/M3 recommended. The code auto-uses Apple MPS when available.
- RAM: 8 GB minimum; 16 GB recommended for larger images and smoother generation.
- Disk: ~3–6 GB free for model weights (depending on format) plus cache.
- Python: 3.10+ (tested with 3.11)
- macOS: 13+ recommended for stable MPS; Linux works on CPU as well.

Tips if you run into memory issues (especially on MPS):
- Reduce image size with the UI controls or use smaller `--max-pixels` / `--max-vision-tokens`.
- Prefer `--mode greedy` for shorter generations.
- As a last resort, switch to CPU: `--device cpu` (slower but robust).


## Citation

If you find our work helpful, feel free to give us a cite.

```
@article{Qwen2-VL,
  title={Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution}, 
  author={Peng Wang and Shuai Bai and Sinan Tan and Shijie Wang and Zhihao Fan and Jinze Bai and Keqin Chen and Xuejing Liu and Jialin Wang and Wenbin Ge and Yang Fan and Kai Dang and Mengfei Du and Xuancheng Ren and Rui Men and Dayiheng Liu and Chang Zhou and Jingren Zhou and Junyang Lin},
  journal={arXiv preprint arXiv:2409.12191},
  year={2024}
}

@article{Qwen-VL,
  title={Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond},
  author={Bai, Jinze and Bai, Shuai and Yang, Shusheng and Wang, Shijie and Tan, Sinan and Wang, Peng and Lin, Junyang and Zhou, Chang and Zhou, Jingren},
  journal={arXiv preprint arXiv:2308.12966},
  year={2023}
}
```
