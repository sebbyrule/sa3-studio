"""Audio post-processing tools: seamless loops, BPM/key analysis, audio→MIDI."""

import torch

# Krumhansl-Schmuckler key profiles (major / minor), indexed from C.
_MAJOR_PROFILE = [
    6.35,
    2.23,
    3.48,
    2.33,
    4.38,
    4.09,
    2.52,
    5.19,
    2.39,
    3.66,
    2.29,
    2.88,
]
_MINOR_PROFILE = [
    6.33,
    2.68,
    3.52,
    5.38,
    2.60,
    3.53,
    2.54,
    4.75,
    3.98,
    2.69,
    3.34,
    3.17,
]
_PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _to_mono_numpy(tensor: torch.Tensor):
    """Convert a (channels, samples) tensor to a 1D float32 numpy array."""
    import numpy as np

    arr = tensor.detach().cpu().float()
    if arr.dim() == 3:
        arr = arr[0]
    if arr.dim() == 2:
        arr = arr.mean(dim=0)
    return arr.numpy().astype(np.float32)


# --------------------------------------------------------------------------- #
# Seamless loops
# --------------------------------------------------------------------------- #
def make_seamless_loop(
    tensor: torch.Tensor, sample_rate: int, crossfade_seconds: float = 0.5
) -> torch.Tensor:
    """Make audio loop seamlessly by equal-power crossfading the tail into the head.

    The returned clip is ``crossfade_seconds`` shorter than the input; when played
    end-to-end on repeat, the seam between loops is inaudible.

    Args:
        tensor: Audio (channels, samples).
        sample_rate: Sample rate in Hz.
        crossfade_seconds: Length of the crossfade region.

    Returns:
        A new (channels, samples) tensor ready to loop.
    """
    audio = tensor.detach().cpu().float()
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)
    elif audio.dim() == 3:
        audio = audio[0]

    n = audio.shape[-1]
    fade = int(crossfade_seconds * sample_rate)
    fade = max(1, min(fade, n // 2))

    # Equal-power fade curves over the crossfade region.
    t = torch.linspace(0, 1, fade)
    fade_in = torch.sqrt(t)
    fade_out = torch.sqrt(1.0 - t)

    head = audio[..., :fade]
    tail = audio[..., n - fade : n]
    body = audio[..., fade : n - fade]

    blended = head * fade_in + tail * fade_out
    return torch.cat([blended, body], dim=-1).contiguous()


# --------------------------------------------------------------------------- #
# BPM / key analysis
# --------------------------------------------------------------------------- #
def estimate_key(y, sr: int) -> str:
    """Estimate the musical key via the Krumhansl-Schmuckler algorithm.

    Returns a string like "A minor" / "C major".
    """
    import librosa
    import numpy as np

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)
    if chroma_mean.sum() <= 0:
        return "unknown"
    chroma_mean = chroma_mean / chroma_mean.sum()

    major = np.array(_MAJOR_PROFILE)
    minor = np.array(_MINOR_PROFILE)

    best_score = -np.inf
    best_key = "unknown"
    for i in range(12):
        for profile, mode in ((major, "major"), (minor, "minor")):
            rotated = np.roll(profile, i)
            score = float(np.corrcoef(chroma_mean, rotated)[0, 1])
            if score > best_score:
                best_score = score
                best_key = f"{_PITCH_CLASSES[i]} {mode}"
    return best_key


def analyze_audio(tensor: torch.Tensor, sample_rate: int) -> dict:
    """Analyze audio for tempo (BPM) and musical key.

    Returns:
        {"bpm": int, "key": str}. Values may be 0/"unknown" on failure.
    """
    try:
        import librosa
        import numpy as np

        y = _to_mono_numpy(tensor)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sample_rate)
        # librosa >=0.10 returns tempo as a numpy array; extract a scalar safely.
        tempo_val = float(np.atleast_1d(tempo).ravel()[0]) if tempo is not None else 0.0
        bpm = int(round(tempo_val))
        key = estimate_key(y, sample_rate)
        return {"bpm": bpm, "key": key}
    except Exception as exc:  # pragma: no cover - analysis is best-effort
        print(f"Audio analysis failed: {exc}")
        return {"bpm": 0, "key": "unknown"}


# --------------------------------------------------------------------------- #
# Audio -> MIDI (monophonic)
# --------------------------------------------------------------------------- #
def audio_to_midi(
    tensor: torch.Tensor,
    sample_rate: int,
    out_path: str,
    fmin: str = "C2",
    fmax: str = "C7",
    min_note_seconds: float = 0.06,
) -> str | None:
    """Transcribe (monophonic) audio to a MIDI file via librosa's pyin tracker.

    Best run on a single melodic source — e.g. a separated bass or vocal stem —
    since it tracks one pitch at a time.

    Returns:
        Path to the written .mid file, or None if no notes were detected.
    """
    import librosa
    import numpy as np
    import pretty_midi

    y = _to_mono_numpy(tensor)
    hop_length = 512
    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz(fmin),
        fmax=librosa.note_to_hz(fmax),
        sr=sample_rate,
        hop_length=hop_length,
    )
    frame_time = hop_length / float(sample_rate)

    instrument = pretty_midi.Instrument(program=0)
    cur_pitch = None
    start_idx = 0

    def _flush(end_idx: int):
        if cur_pitch is None:
            return
        start = start_idx * frame_time
        end = end_idx * frame_time
        if end - start >= min_note_seconds:
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=100, pitch=int(cur_pitch), start=start, end=end
                )
            )

    for i, (freq, voiced) in enumerate(zip(f0, voiced_flag, strict=False)):
        pitch = None
        if voiced and freq is not None and not np.isnan(freq):
            pitch = int(round(librosa.hz_to_midi(freq)))
        if pitch != cur_pitch:
            _flush(i)
            cur_pitch = pitch
            start_idx = i
    _flush(len(f0))

    if not instrument.notes:
        return None

    pm = pretty_midi.PrettyMIDI()
    pm.instruments.append(instrument)
    pm.write(out_path)
    return out_path
