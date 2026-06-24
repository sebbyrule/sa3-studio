"""Demucs stem separation engine.

Integrates the Demucs repo (https://github.com/facebookresearch/demucs)
directly via its low-level modules (`pretrained`, `apply`, `audio`) — the same
ones the `demucs.separate` CLI uses internally — rather than the optional
high-level `demucs.api` wrapper, which is not present in every Demucs build.

A small ``DemucsSeparator`` class reproduces the only surface the rest of the
app needs: ``separate_audio_file(path, two_stems=...)`` and ``.samplerate``.
"""

from typing import Optional

import torch

# Global separator singleton, keyed by the model it was built for.
_separator: Optional["DemucsSeparator"] = None


class DemucsSeparator:
    """Thin wrapper over Demucs' low-level separation pipeline."""

    def __init__(
        self,
        model_name: str,
        device: str,
        segment: float | None,
        shifts: int,
        overlap: float,
        progress: bool = True,
    ):
        from demucs.apply import BagOfModels, apply_model
        from demucs.pretrained import get_model

        self._apply_model = apply_model
        self.model_name = model_name
        self.device = device
        self.shifts = shifts
        self.overlap = overlap
        self.progress = progress

        self.model = get_model(model_name)
        self.model.to(device)
        self.model.eval()

        # Clamp the requested segment to the model's own maximum. Transformer
        # models (htdemucs) are trained on a fixed segment (~7.8s) and break if
        # asked to process longer chunks, so we never exceed it.
        subs = (
            self.model.models if isinstance(self.model, BagOfModels) else [self.model]
        )
        model_max = min(
            (float(s.segment) for s in subs if getattr(s, "segment", None)),
            default=None,
        )
        if segment and model_max:
            self.segment = min(float(segment), model_max)
        elif segment:
            self.segment = float(segment)
        else:
            self.segment = model_max

    @property
    def samplerate(self) -> int:
        return self.model.samplerate

    @property
    def sources(self) -> list:
        return list(self.model.sources)

    def _load_track(self, path: str) -> torch.Tensor:
        """Load an audio file as a (channels, samples) tensor at the model rate."""
        import torchaudio as ta
        from demucs.audio import AudioFile, convert_audio

        try:
            wav = AudioFile(path).read(
                streams=0,
                samplerate=self.model.samplerate,
                channels=self.model.audio_channels,
            )
        except Exception:
            # Fall back to torchaudio when ffmpeg is unavailable.
            wav, sr = ta.load(str(path))
            wav = convert_audio(
                wav, sr, self.model.samplerate, self.model.audio_channels
            )
        return wav

    def _apply(self, wav: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the model on a (channels, samples) tensor, returning a stem dict."""
        # Normalize exactly as the Demucs CLI does, then restore scale afterwards.
        ref = wav.mean(0)
        wav = (wav - ref.mean()) / ref.std()

        with torch.no_grad():
            sources = self._apply_model(
                self.model,
                wav[None],
                device=self.device,
                shifts=self.shifts,
                split=True,
                overlap=self.overlap,
                progress=self.progress,
                segment=self.segment,
            )[0]

        sources = sources * ref.std() + ref.mean()
        return {
            name: src for name, src in zip(self.model.sources, sources, strict=False)
        }

    def separate_audio_file(
        self, path: str, two_stems: str | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Separate a file. Returns (original_mix, {stem_name: tensor}).

        If ``two_stems`` is given, collapses the result into the target stem plus
        an ``accompaniment`` stem (sum of all other sources).
        """
        wav = self._load_track(path)
        stems = self._apply(wav)

        if two_stems is not None:
            if two_stems not in stems:
                raise ValueError(
                    f"Unknown target '{two_stems}'. Available: {list(stems)}"
                )
            accompaniment = sum(src for name, src in stems.items() if name != two_stems)
            stems = {two_stems: stems[two_stems], "accompaniment": accompaniment}

        return wav, stems


def load_separator(model_name: str = "htdemucs") -> DemucsSeparator:
    """Load or return the cached DemucsSeparator singleton.

    Rebuilds the separator if a different model is requested.

    Args:
        model_name: Demucs model variant (htdemucs, htdemucs_ft, mdx, etc.).

    Returns:
        Loaded DemucsSeparator instance.
    """
    global _separator
    if _separator is not None and _separator.model_name == model_name:
        return _separator

    from sa3_studio.config import get_demucs_segment, get_device

    device = get_device()
    segment = get_demucs_segment()

    print(f"Loading Demucs model: {model_name} on device: {device}")
    _separator = DemucsSeparator(
        model_name=model_name,
        device=device,
        segment=segment,
        shifts=2,
        overlap=0.25,
        progress=True,
    )
    return _separator


def separate_stems(
    audio_path: str,
    model_name: str | None = None,
) -> dict[str, tuple[int, torch.Tensor]]:
    """Separate an audio file into individual stems.

    Args:
        audio_path: Path to the input WAV/audio file.
        model_name: Override Demucs model name (defaults to config).

    Returns:
        Dict mapping stem names to (sample_rate, tensor) tuples.
        Keys: 'vocals', 'drums', 'bass', 'other'
    """
    from sa3_studio.config import get_demucs_model

    separator = load_separator(model_name or get_demucs_model())
    _, separated = separator.separate_audio_file(audio_path)

    sr = separator.samplerate
    return {name: (sr, tensor.cpu()) for name, tensor in separated.items()}


def separate_two_stems(
    audio_path: str,
    target: str = "vocals",
    model_name: str | None = None,
) -> dict[str, tuple[int, torch.Tensor]]:
    """Separate an audio file into two stems (target + accompaniment).

    Args:
        audio_path: Path to the input WAV/audio file.
        target: Which stem to isolate ('vocals', 'drums', 'bass', or 'other').
        model_name: Override Demucs model name.

    Returns:
        Dict with keys '{target}' and 'accompaniment'.
    """
    from sa3_studio.config import get_demucs_model

    separator = load_separator(model_name or get_demucs_model())
    _, separated = separator.separate_audio_file(audio_path, two_stems=target)

    sr = separator.samplerate
    return {name: (sr, tensor.cpu()) for name, tensor in separated.items()}


def reset_separator():
    """Reset the separator singleton."""
    global _separator
    _separator = None
