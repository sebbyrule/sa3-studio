"""Stable Audio 3 generation engine."""

import random
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from stable_audio_3 import StableAudioModel

# SA3 always outputs at 44.1kHz.
SAMPLE_RATE = 44100

# Largest seed we generate for the "random" case; stays within int32 for safety.
_MAX_SEED = 2**31 - 1

# Global model singleton + the name it was loaded for (so we can hot-swap models).
_model = None
_model_name: str | None = None
# UI-selected model override ("auto"/None falls back to config detection).
_forced_model_name: str | None = None


def set_active_model(name: str | None) -> None:
    """Set the model the next generation should use, unloading the current one.

    The new model loads lazily on the next generate call (so switching in the UI
    is instant and the heavy load happens on demand).
    """
    global _forced_model_name
    _forced_model_name = name if name and name != "auto" else None
    reset_model()


def load_model(
    model_name: str | None = None, model_half: bool | None = None
) -> "StableAudioModel":
    """Load or return the cached StableAudioModel singleton.

    Rebuilds the model if a different model name is requested (runtime switching).

    Args:
        model_name: Override model name (defaults to config auto-detection).
        model_half: Override fp16 setting (defaults to config).
    Returns:
        Loaded StableAudioModel instance.
    """
    global _model, _model_name

    from sa3_studio.config import get_device, get_model_half, get_model_name

    name = model_name or _forced_model_name or get_model_name()
    if _model is not None and _model_name == name:
        return _model

    from stable_audio_3 import StableAudioModel

    device = get_device()
    half = get_model_half() if model_half is None else model_half

    print(f"Loading Stable Audio 3 model: {name} on device: {device} (fp16={half})")
    _model = StableAudioModel.from_pretrained(name, device=device, model_half=half)
    _model_name = name
    return _model


def get_loaded_model_name() -> str | None:
    """Return the name of the currently loaded model, or None if not loaded."""
    return _model_name


def resolve_seed(seed: int) -> int:
    """Resolve a seed: -1 (or negative/None) becomes a concrete random seed.

    Returning the concrete seed lets the UI display it so a result is reproducible.
    """
    if seed is None or int(seed) < 0:
        return random.randint(0, _MAX_SEED)
    return int(seed)


def _to_2d(audio) -> torch.Tensor:
    """Reduce a model.generate() result to a single 2D (channels, samples) tensor.

    SA3 returns a 3D (batch, channels, samples) tensor; take the first item.
    Tolerates a bare 2D tensor or a (sr, tensor) tuple too.
    """
    if isinstance(audio, tuple):
        audio = audio[1]
    audio = audio.cpu()
    if audio.dim() == 3:
        audio = audio[0]
    elif audio.dim() == 1:
        audio = audio.unsqueeze(0)
    return audio


def generate_text_to_audio(
    prompt: str,
    duration: float = 30.0,
    negative_prompt: str | None = None,
    seed: int = -1,
    steps: int = 8,
    cfg_scale: float = 1.0,
) -> tuple[int, torch.Tensor, int]:
    """Generate audio from a text prompt.

    Returns:
        Tuple of (sample_rate, audio_tensor, seed). The resolved seed is returned
        so the result can be reproduced.
    """
    model = load_model()
    seed = resolve_seed(seed)
    audio = model.generate(
        prompt=prompt,
        duration=duration,
        negative_prompt=negative_prompt,
        seed=seed,
        steps=steps,
        cfg_scale=cfg_scale,
    )
    return (SAMPLE_RATE, _to_2d(audio), seed)


def generate_variations(
    prompt: str,
    n: int = 1,
    duration: float = 30.0,
    negative_prompt: str | None = None,
    seed: int = -1,
    steps: int = 8,
    cfg_scale: float = 1.0,
    progress=None,
) -> list[tuple[int, torch.Tensor, int]]:
    """Generate ``n`` variations of a prompt using consecutive seeds.

    Looping with incrementing seeds (rather than one batched call) keeps every
    variation independently reproducible.

    Args:
        progress: Optional callable ``progress(fraction, desc)`` for UI updates.

    Returns:
        List of (sample_rate, audio_tensor, seed) tuples, one per variation.
    """
    base_seed = resolve_seed(seed)
    results = []
    for i in range(max(1, int(n))):
        if progress is not None:
            progress(i / max(1, n), desc=f"Generating variation {i + 1}/{n}")
        results.append(
            generate_text_to_audio(
                prompt=prompt,
                duration=duration,
                negative_prompt=negative_prompt,
                seed=base_seed + i,
                steps=steps,
                cfg_scale=cfg_scale,
            )
        )
    return results


def generate_audio_to_audio(
    init_audio_tuple: tuple[int, torch.Tensor],
    prompt: str,
    init_noise_level: float = 0.9,
    duration: float = 30.0,
    negative_prompt: str | None = None,
    seed: int = -1,
    steps: int = 8,
    cfg_scale: float = 1.0,
) -> tuple[int, torch.Tensor, int]:
    """Edit existing audio using a prompt to steer style/mood.

    Returns:
        Tuple of (sample_rate, audio_tensor, seed).
    """
    model = load_model()
    seed = resolve_seed(seed)
    audio = model.generate(
        init_audio=init_audio_tuple,
        init_noise_level=init_noise_level,
        prompt=prompt,
        duration=duration,
        negative_prompt=negative_prompt,
        seed=seed,
        steps=steps,
        cfg_scale=cfg_scale,
    )
    return (SAMPLE_RATE, _to_2d(audio), seed)


def generate_inpaint(
    inpaint_audio_tuple: tuple[int, torch.Tensor],
    mask_start_seconds: float,
    mask_end_seconds: float,
    prompt: str,
    duration: float | None = None,
    negative_prompt: str | None = None,
    seed: int = -1,
    steps: int = 8,
    cfg_scale: float = 1.0,
) -> tuple[int, torch.Tensor, int]:
    """Regenerate a specific region of audio while keeping the rest intact.

    Returns:
        Tuple of (sample_rate, audio_tensor, seed).
    """
    model = load_model()
    seed = resolve_seed(seed)
    kwargs = dict(
        inpaint_audio=inpaint_audio_tuple,
        inpaint_mask_start_seconds=mask_start_seconds,
        inpaint_mask_end_seconds=mask_end_seconds,
        prompt=prompt,
        negative_prompt=negative_prompt,
        seed=seed,
        steps=steps,
        cfg_scale=cfg_scale,
    )
    if duration is not None:
        kwargs["duration"] = duration
    audio = model.generate(**kwargs)
    return (SAMPLE_RATE, _to_2d(audio), seed)


def generate_continuation(
    audio_tuple: tuple[int, torch.Tensor],
    prompt: str,
    extend_seconds: float = 15.0,
    negative_prompt: str | None = None,
    seed: int = -1,
    steps: int = 8,
    cfg_scale: float = 1.0,
) -> tuple[int, torch.Tensor, int]:
    """Extend a track by generating new audio after it (continuation).

    Implemented via inpainting: the existing audio is kept and the appended tail
    region is regenerated to match the prompt.

    Returns:
        Tuple of (sample_rate, audio_tensor, seed).
    """
    sr_in, tensor_in = audio_tuple
    orig_seconds = tensor_in.shape[-1] / float(sr_in)
    total = orig_seconds + max(0.5, float(extend_seconds))
    return generate_inpaint(
        inpaint_audio_tuple=audio_tuple,
        mask_start_seconds=orig_seconds,
        mask_end_seconds=total,
        prompt=prompt,
        duration=total,
        negative_prompt=negative_prompt,
        seed=seed,
        steps=steps,
        cfg_scale=cfg_scale,
    )


def reset_model():
    """Reset the model singleton (useful for testing or switching models)."""
    global _model, _model_name
    _model = None
    _model_name = None
