"""Tests for audio_tools: seamless loop, BPM/key analysis, audio->MIDI."""

import math
import tempfile
from pathlib import Path

import torch

from sa3_studio.audio_tools import (
    analyze_audio,
    audio_to_midi,
    make_seamless_loop,
)


def _sine(freq: float, seconds: float, sr: int = 44100) -> torch.Tensor:
    t = torch.arange(int(seconds * sr)) / sr
    wave = torch.sin(2 * math.pi * freq * t)
    return wave.unsqueeze(0)  # (1, samples)


def test_make_seamless_loop_shortens_by_crossfade():
    """Loop output is shorter than input by ~the crossfade length."""
    sr = 44100
    audio = _sine(220.0, 3.0, sr)
    looped = make_seamless_loop(audio, sr, crossfade_seconds=0.5)
    expected = audio.shape[-1] - int(0.5 * sr)
    assert looped.shape[-1] == expected
    assert looped.dim() == 2


def test_make_seamless_loop_endpoints_close():
    """The loop's end should be close in value to its start (seamless)."""
    sr = 44100
    audio = _sine(220.0, 2.0, sr)
    looped = make_seamless_loop(audio, sr, crossfade_seconds=0.4)
    # Average the first/last few samples to compare boundary energy.
    head = looped[..., :64].abs().mean()
    tail = looped[..., -64:].abs().mean()
    assert abs(float(head) - float(tail)) < 0.2


def _click_track(seconds: float, interval: float, sr: int = 44100) -> torch.Tensor:
    """A tone with periodic clicks so tempo is actually detectable."""
    t = torch.arange(int(seconds * sr)) / sr
    wave = torch.sin(2 * math.pi * 440.0 * t)
    step = int(interval * sr)
    for i in range(0, wave.shape[0], step):
        wave[i : i + 200] += 1.0
    return wave.unsqueeze(0)


def test_analyze_audio_returns_bpm_and_key():
    """Analysis returns a real (non-zero) BPM and a known key for a beat track."""
    sr = 44100
    # Clicks every 0.5s -> 120 BPM.
    audio = _click_track(6.0, 0.5, sr)
    result = analyze_audio(audio, sr)
    assert isinstance(result["bpm"], int) and result["bpm"] > 0
    assert isinstance(result["key"], str) and result["key"] != "unknown"


def test_analyze_audio_detects_tempo_near_120():
    """A 0.5s click interval should be detected as ~120 BPM (or a harmonic)."""
    sr = 44100
    audio = _click_track(8.0, 0.5, sr)
    bpm = analyze_audio(audio, sr)["bpm"]
    # Allow octave-related tempo estimates (60/120/240).
    assert any(abs(bpm - t) <= 5 for t in (60, 120, 240))


def test_audio_to_midi_detects_note():
    """A steady tone transcribes to at least one MIDI note."""
    sr = 44100
    audio = _sine(440.0, 1.5, sr)  # A4 = MIDI 69
    with tempfile.TemporaryDirectory() as tmpdir:
        out = str(Path(tmpdir) / "out.mid")
        result = audio_to_midi(audio, sr, out)
        assert result is not None
        assert Path(result).exists()

        import pretty_midi

        pm = pretty_midi.PrettyMIDI(result)
        pitches = [n.pitch for inst in pm.instruments for n in inst.notes]
        assert pitches  # at least one note
        # Detected pitch should be near A4 (MIDI 69).
        assert any(abs(p - 69) <= 1 for p in pitches)
