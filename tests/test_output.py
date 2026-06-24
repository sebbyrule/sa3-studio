"""Tests for output module."""

import tempfile
from pathlib import Path

import torch

from sa3_studio.output import (
    generate_output_filename,
    list_outputs,
    read_metadata_sidecar,
    save_audio,
    write_metadata_sidecar,
)


def test_save_audio():
    """Audio tensor saves correctly as WAV."""
    with tempfile.TemporaryDirectory() as tmpdir:
        sr = 44100
        audio = torch.randn(2, sr)  # 1 second stereo
        filepath = save_audio(audio, sr, str(Path(tmpdir) / "test.wav"))

        assert Path(filepath).exists()
        assert Path(filepath).stat().st_size > 0


def test_save_audio_squeezes_batch_dim():
    """A 3D (batch, channels, samples) tensor is saved without error."""
    with tempfile.TemporaryDirectory() as tmpdir:
        sr = 44100
        audio = torch.randn(1, 2, sr)  # batched, as SA3 returns
        filepath = save_audio(audio, sr, str(Path(tmpdir) / "batched.wav"))
        assert Path(filepath).exists()


def test_save_audio_flac_format():
    """FLAC export honors the fmt override and writes a .flac file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        sr = 44100
        audio = torch.randn(2, sr)
        filepath = save_audio(audio, sr, str(Path(tmpdir) / "song.wav"), fmt="flac")
        assert filepath.endswith(".flac")
        assert Path(filepath).exists()


def test_metadata_sidecar_roundtrip():
    """Metadata written next to a file reads back identically."""
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = str(Path(tmpdir) / "track.wav")
        Path(audio_path).write_bytes(b"fake")
        write_metadata_sidecar(audio_path, {"prompt": "hello", "seed": 7})
        meta = read_metadata_sidecar(audio_path)
        assert meta["prompt"] == "hello"
        assert meta["seed"] == 7
        assert "created" in meta


def test_list_outputs_newest_first():
    """list_outputs returns audio files sorted newest-first."""
    with tempfile.TemporaryDirectory() as tmpdir:
        d = Path(tmpdir)
        sr = 44100
        a = save_audio(torch.randn(2, sr), sr, str(d / "a.wav"))
        b = save_audio(torch.randn(2, sr), sr, str(d / "b.wav"))
        # Bump b's mtime so it is newest.
        import os
        import time

        os.utime(b, (time.time() + 10, time.time() + 10))
        listing = list_outputs(d)
        names = [Path(p).name for p in listing]
        assert names[0] == "b.wav"  # newest first
        assert set(names) == {"a.wav", "b.wav"}
        assert {Path(a).name, Path(b).name} == {"a.wav", "b.wav"}


def test_generate_output_filename():
    """Prompt is sanitized into a valid filename."""
    name = generate_output_filename("My Song - Test Track!")
    assert "My_Song_-_Test_Track" in name or "My_Song_Test_Track" in name.replace(
        "-", "_"
    )
    assert name.endswith(".wav")


def test_generate_output_filename_empty():
    """Empty prompt produces 'generated' filename."""
    name = generate_output_filename("")
    assert name == "generated.wav"
