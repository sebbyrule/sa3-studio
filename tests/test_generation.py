"""Tests for generation module.

These exercise the public wrapper functions, which normalize the underlying
``StableAudioModel.generate`` return value (a bare tensor) into the
``(sample_rate, tensor)`` tuple the rest of the app expects.
"""

import torch

from sa3_studio.generation import (
    generate_audio_to_audio,
    generate_inpaint,
    generate_text_to_audio,
    load_model,
    reset_model,
)


def test_load_model_singleton():
    """Model is loaded once and cached."""
    reset_model()
    model1 = load_model("small-music")
    model2 = load_model("small-music")
    assert model1 is model2


def test_resolve_seed():
    """resolve_seed turns -1 into a concrete non-negative seed and passes others through."""
    from sa3_studio.generation import resolve_seed

    assert resolve_seed(123) == 123
    rand = resolve_seed(-1)
    assert isinstance(rand, int) and rand >= 0


def test_generate_text_to_audio_shape():
    """Text-to-audio returns a 2D tensor and the resolved seed."""
    reset_model()
    sr, audio, seed = generate_text_to_audio(prompt="test", duration=5.0, steps=4)
    assert sr == 44100
    assert audio.dim() == 2  # batch dim squeezed -> (channels, samples)
    assert audio.shape[-1] == sr * 5
    assert isinstance(seed, int) and seed >= 0


def test_generate_text_to_audio_seed_reproducible():
    """A fixed seed is echoed back so results are reproducible."""
    reset_model()
    _, _, seed = generate_text_to_audio(prompt="test", duration=5.0, steps=4, seed=42)
    assert seed == 42


def test_generate_variations_count_and_seeds():
    """Variations returns n results with consecutive seeds."""
    from sa3_studio.generation import generate_variations

    reset_model()
    results = generate_variations(prompt="test", n=2, duration=5.0, steps=4, seed=100)
    assert len(results) == 2
    seeds = [s for (_, _, s) in results]
    assert seeds == [100, 101]


def test_generate_audio_to_audio_shape():
    """Audio-to-audio returns a 2D tensor and seed."""
    reset_model()
    dummy = torch.randn(2, 44100 * 5)
    sr, audio, seed = generate_audio_to_audio(
        (44100, dummy), prompt="test edit", init_noise_level=0.9, duration=5.0, steps=4
    )
    assert sr == 44100
    assert audio.dim() == 2
    assert isinstance(seed, int)


def test_generate_inpaint_shape():
    """Inpainting returns a 2D tensor and seed."""
    reset_model()
    dummy = torch.randn(2, 44100 * 5)
    sr, audio, seed = generate_inpaint(
        (44100, dummy),
        mask_start_seconds=1.0,
        mask_end_seconds=3.0,
        prompt="test inpaint",
        duration=5.0,
        steps=4,
    )
    assert sr == 44100
    assert audio.dim() == 2
    assert isinstance(seed, int)
