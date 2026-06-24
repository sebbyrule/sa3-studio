<div align="center">

# 🎵 SA3 Studio

**A local, GPU-accelerated studio for AI music generation and stem separation.**

Generate music from text with [Stable Audio 3](https://github.com/Stability-AI/stable-audio-3),
edit and extend it, then split any track into stems with
[Demucs](https://github.com/facebookresearch/demucs) — all from one Gradio UI.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Built with Gradio](https://img.shields.io/badge/built%20with-Gradio-f97316.svg)](https://www.gradio.app/)

</div>

---

## Overview

SA3 Studio wraps two state-of-the-art open audio models behind a single, friendly
interface and adds the production conveniences they're missing — reproducible seeds,
batch variations, seamless loops, BPM/key detection, multi-format export, a remix
desk, and audio-to-MIDI. Everything runs **locally**; no API keys, no uploads.

## ✨ Features

| Tab | What you can do |
| --- | --- |
| 🎤 **Generate** | Text-to-audio with prompt presets, **batch variations** (up to 4), per-result **seed** display for reproducibility, optional **seamless looping**, and automatic **BPM / key detection**. |
| ✏️ **Edit** | **Audio-to-audio** restyling, **inpainting** (regenerate a region), and **continuation** (extend a track by *N* seconds). |
| 🎛️ **Stems** | Split into vocals/drums/bass/other (or 2-stem); a **Remix Studio** (per-stem level + mute); one-click **karaoke / acapella** export; and **stem → MIDI** transcription. |
| 🗂️ **History** | Browse past outputs with playback and the prompt/seed/params metadata stored beside each file. |

**Across the app:** one-click **"Send to"** routing between tabs · per-result
**download** buttons · multi-format export (**wav / flac / mp3**) ·
**timestamped filenames** (repeat prompts never overwrite) · live **VRAM** readout ·
runtime **model switching** · **fp16** inference on CUDA.

## 📋 Requirements

- **Python 3.10+**
- **[uv](https://github.com/astral-sh/uv)** package manager
- **(Optional) NVIDIA GPU** — recommended for the higher-quality `medium` model.
  The `small-music` model runs on CPU.
- **FFmpeg** — for mp3 export and broad input-format support.

> Models (~1–9 GB) download automatically from Hugging Face on first use.

## 🚀 Quick Start

```bash
git clone https://github.com/sebastianmanczak/sa3-studio.git
cd sa3-studio
uv sync
uv run python run_gradio.py
```

Then open the printed local URL (default: <http://localhost:7860>).

### GPU notes

The project pins the CUDA **cu128** build of PyTorch (see `pyproject.toml`), which
supports current NVIDIA GPUs including **Blackwell / RTX 50-series (sm_120)**.
If you don't have an NVIDIA GPU, remove the `[tool.uv.sources]` block from
`pyproject.toml` before `uv sync` to fall back to the CPU wheels.

## ⚙️ Configuration

All settings live in [`config.yaml`](config.yaml); every value also has a sane
default, so the file is optional.

| Setting | Default | Description |
| --- | --- | --- |
| `model` | `auto` | `small-music`, `medium`, or `auto` (GPU → `medium`, else `small-music`). |
| `device` | `auto` | `cuda`, `mps`, `cpu`, or `auto`. |
| `output_dir` | `outputs` | Where generated audio, stems, and MIDI are written. |
| `demucs_model` | `htdemucs` | Demucs model variant. |
| `demucs_segment` | `16` | Demucs segment length (s); clamped to the model's max. |
| `model_half` | `auto` | fp16 for SA3. `auto` = fp16 on CUDA, fp32 elsewhere. |
| `output_format` | `wav` | Default export format: `wav`, `flac`, or `mp3`. |
| `hf_cache_dir` | *(empty)* | Custom Hugging Face cache path (e.g. a larger drive). |

## 🗂️ Project Structure

```text
sa3-studio/
├── src/sa3_studio/
│   ├── config.py        # YAML config + hardware/model auto-detection
│   ├── generation.py    # Stable Audio 3 wrappers (T2A, A2A, inpaint, continue)
│   ├── separation.py    # Demucs stem separation (low-level API wrapper)
│   ├── output.py        # Saving audio/stems, ZIPs, metadata sidecars
│   ├── audio_tools.py   # Seamless loops, BPM/key analysis, audio→MIDI
│   ├── run_gradio.py    # Console-script entry point
│   └── ui/app.py        # Gradio Blocks UI + event handlers
├── tests/               # Pytest suite (unit + light GPU integration)
├── docs/ARCHITECTURE.md # Design & data-flow reference
├── config.yaml          # Default configuration
└── run_gradio.py        # `python run_gradio.py` launcher
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for how the pieces fit together.

## 🧪 Development

```bash
uv sync                       # installs runtime + dev tools (pytest, ruff)
uv run ruff check src tests   # lint
uv run pytest                 # run the test suite
```

> **Heads-up:** `tests/test_generation.py` and `tests/test_separation.py` run
> *real* model inference and download weights on first run, so the full suite is
> slow (minutes) and benefits from a GPU. The `config`, `output`, and
> `audio_tools` tests are fast and dependency-light.

## 🩺 Troubleshooting

- **`flash_attn not installed` / triton warnings on startup** — harmless. SA3
  falls back to PyTorch's built-in fused (cuDNN) attention, which is already fast.
  These messages are silenced at launch where possible.
- **Out of VRAM** — switch to the `small-music` model (header dropdown or
  `config.yaml`), or keep `model_half: auto` (fp16) enabled.
- **mp3 export fails** — install FFmpeg; the app falls back to WAV if it can't encode.
- **First run is slow** — model weights are downloading; subsequent runs are fast.

## 🙏 Acknowledgements

- [Stable Audio 3](https://github.com/Stability-AI/stable-audio-3) — Stability AI
- [Demucs](https://github.com/facebookresearch/demucs) — Meta AI Research
- [librosa](https://librosa.org/) · [Gradio](https://www.gradio.app/) · [PyTorch](https://pytorch.org/)

## 📄 License

Released under the [MIT License](LICENSE). Model weights are subject to their own
respective licenses.
