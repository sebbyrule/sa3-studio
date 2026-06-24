"""Configuration management for SA3 Studio."""

import os
from functools import cache
from pathlib import Path

import yaml


@cache
def _load_config(path: str | None = None) -> dict:
    """Load config.yaml, falling back to defaults if not found.

    Cached: the config file is read from disk once per path. Call
    ``_load_config.cache_clear()`` if the file changes at runtime.
    """
    defaults = {
        "model": "auto",
        "device": "auto",
        "output_dir": "outputs",
        "demucs_model": "htdemucs",
        "demucs_segment": 16,
        # "auto" -> fp16 on CUDA, fp32 on CPU/MPS. Or force True/False.
        "model_half": "auto",
        # Default export format for generated/edited audio: wav | flac | mp3.
        "output_format": "wav",
    }
    config_path = (
        Path(path) if path else Path(__file__).parent.parent.parent / "config.yaml"
    )
    if config_path.exists():
        with open(config_path) as f:
            user_config = yaml.safe_load(f) or {}
        defaults.update(user_config)
    return defaults


def get_model_name() -> str:
    """Return the model name to use, resolving 'auto' based on hardware."""
    config = _load_config()
    if config["model"] != "auto":
        return config["model"]
    # Auto-detect GPU
    try:
        import torch

        if torch.cuda.is_available():
            return "medium"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "small-music"  # CoreML support for small only at time of writing
    except ImportError:
        pass
    return "small-music"


def get_device() -> str:
    """Return the device string to use."""
    config = _load_config()
    if config["device"] != "auto":
        return config["device"]
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def get_output_dir() -> Path:
    """Return the output directory path, creating it if needed."""
    config = _load_config()
    output_path = Path(config["output_dir"])
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def get_demucs_model() -> str:
    """Return the Demucs model variant to use."""
    config = _load_config()
    return config.get("demucs_model", "htdemucs")


def get_demucs_segment() -> int:
    """Return the segment length for Demucs in seconds."""
    config = _load_config()
    return config.get("demucs_segment", 16)


def get_model_half() -> bool:
    """Return whether to load the SA3 model in half precision (fp16).

    Resolves "auto" to True on CUDA (faster, ~half the VRAM) and False
    otherwise, since fp16 on CPU/MPS is slow or unsupported.
    """
    config = _load_config()
    value = config.get("model_half", "auto")
    if isinstance(value, bool):
        return value
    if str(value).lower() in ("true", "1", "yes", "on"):
        return True
    if str(value).lower() in ("false", "0", "no", "off"):
        return False
    # "auto"
    return get_device() == "cuda"


def get_output_format() -> str:
    """Return the default output audio format (wav | flac | mp3)."""
    config = _load_config()
    fmt = str(config.get("output_format", "wav")).lower().lstrip(".")
    return fmt if fmt in ("wav", "flac", "mp3") else "wav"


def configure_hf_cache():
    """Set HF_HUB_CACHE env var from config if specified.

    Call this once at app startup, before any model loading.
    If hf_cache_dir is empty or not set in config, does nothing (HF uses default).
    """
    config = _load_config()
    cache_dir = config.get("hf_cache_dir", "")
    if cache_dir and str(cache_dir).strip():
        os.environ["HF_HUB_CACHE"] = str(Path(cache_dir).expanduser().resolve())
