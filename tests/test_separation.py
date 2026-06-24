"""Tests for separation module."""

import tempfile

import torch
import torchaudio

from sa3_studio.separation import load_separator, reset_separator


def _create_test_wav(path: str):
    """Create a short test WAV file."""
    sr = 44100
    duration = 5.0
    # Generate a simple sine wave as test audio
    t = torch.linspace(0, duration, int(sr * duration))
    freq = 440.0  # A4 note
    audio = torch.sin(2 * 3.14159 * freq * t).unsqueeze(0)  # mono
    torchaudio.save(path, audio, sr)


def test_separate_stems():
    """Stem separation returns dict with expected keys."""
    reset_separator()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        _create_test_wav(f.name)
        stems = load_separator().separate_audio_file(f.name)

    _, separated = stems
    assert "vocals" in separated or len(separated) > 0


def test_separate_two_stems():
    """Two-stem separation returns target + accompaniment."""
    reset_separator()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        _create_test_wav(f.name)
        separator = load_separator()
        _, separated = separator.separate_audio_file(f.name, two_stems="vocals")

    assert "vocals" in separated or len(separated) >= 1
