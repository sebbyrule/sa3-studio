"""Output management — save audio files, stems, ZIP packages, and metadata."""

import json
import zipfile
from datetime import datetime
from pathlib import Path

import torch

SUPPORTED_FORMATS = ("wav", "flac", "mp3")


def _ensure_2d(tensor: torch.Tensor) -> torch.Tensor:
    """Coerce an audio tensor to 2D (channels, samples) on CPU."""
    tensor = tensor.detach().cpu()
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    elif tensor.dim() == 3:
        tensor = tensor[0]
    return tensor


def save_audio(
    tensor: torch.Tensor,
    sample_rate: int,
    filepath: str,
    fmt: str | None = None,
) -> str:
    """Save an audio tensor to disk in the requested format.

    Args:
        tensor: Audio tensor (channels, samples) — 1D/3D are coerced to 2D.
        sample_rate: Sample rate in Hz.
        filepath: Output file path. If ``fmt`` is given, the extension is forced.
        fmt: Optional format override (wav | flac | mp3). Defaults to the path's
            extension, falling back to wav.

    Returns:
        Absolute path of the saved file.
    """
    path = Path(filepath)
    if fmt:
        fmt = fmt.lower().lstrip(".")
        path = path.with_suffix(f".{fmt}")
    else:
        fmt = path.suffix.lstrip(".").lower() or "wav"
        if not path.suffix:
            path = path.with_suffix(".wav")

    path.parent.mkdir(parents=True, exist_ok=True)
    tensor = _ensure_2d(tensor)

    if fmt == "mp3":
        # soundfile (torchaudio's default backend) can't write mp3; use Demucs'
        # saver, which handles mp3 encoding. Fall back to wav if encoding fails.
        try:
            from demucs.audio import save_audio as demucs_save_audio

            demucs_save_audio(tensor, str(path), samplerate=sample_rate)
        except Exception as exc:  # pragma: no cover - depends on encoder availability
            print(f"mp3 export failed ({exc}); saving WAV instead.")
            path = path.with_suffix(".wav")
            import torchaudio

            torchaudio.save(str(path), tensor, sample_rate)
    else:
        import torchaudio

        torchaudio.save(str(path), tensor, sample_rate)

    return str(path.resolve())


def save_stems(
    stems: dict[str, tuple[int, torch.Tensor]],
    base_name: str,
    output_dir: Path,
    fmt: str = "wav",
) -> list[str]:
    """Save individual stem files from a separation result.

    Returns:
        List of saved file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for stem_name, (sr, tensor) in stems.items():
        filepath = output_dir / f"{base_name}_{stem_name}.{fmt}"
        saved.append(save_audio(tensor, sr, str(filepath), fmt=fmt))
    return saved


def package_as_zip(directory: Path, zip_path: str) -> str:
    """Zip all files in a directory.

    Returns:
        Absolute path of the created ZIP file.
    """
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in directory.iterdir():
            if file_path.is_file():
                zf.write(file_path, file_path.name)
    return str(Path(zip_path).resolve())


def generate_output_filename(prompt: str, extension: str = ".wav") -> str:
    """Generate a sanitized filename from a prompt string."""
    import re

    name = re.sub(r"[^a-zA-Z0-9\s_-]", "", prompt)
    name = re.sub(r"\s+", "_", name).strip("_")
    if not name:
        name = "generated"
    if not extension.startswith("."):
        extension = f".{extension}"
    return f"{name[:80]}{extension}"  # Cap at 80 chars for filesystem safety


def unique_output_path(
    output_dir: Path, prompt: str, fmt: str = "wav", prefix: str = ""
) -> Path:
    """Build a collision-free output path from a prompt.

    Appends a timestamp (and a counter if needed) so generating the same prompt
    twice never overwrites an earlier file or its metadata sidecar.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = generate_output_filename(f"{prefix}{prompt}", extension="").rstrip(".")
    candidate = output_dir / f"{base}_{stamp}.{fmt}"
    counter = 1
    while candidate.exists():
        candidate = output_dir / f"{base}_{stamp}-{counter}.{fmt}"
        counter += 1
    return candidate


def write_metadata_sidecar(audio_path: str, metadata: dict) -> str:
    """Write a JSON sidecar (``<audio>.json``) describing how audio was produced.

    Returns:
        Path to the written sidecar.
    """
    meta = dict(metadata)
    meta.setdefault("created", datetime.now().isoformat(timespec="seconds"))
    sidecar = Path(audio_path).with_suffix(Path(audio_path).suffix + ".json")
    with open(sidecar, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return str(sidecar)


def read_metadata_sidecar(audio_path: str) -> dict:
    """Read the JSON sidecar for an audio file, or {} if none exists."""
    sidecar = Path(audio_path).with_suffix(Path(audio_path).suffix + ".json")
    if sidecar.exists():
        try:
            with open(sidecar, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def list_outputs(output_dir: Path) -> list[str]:
    """List saved audio files in ``output_dir``, newest first."""
    if not output_dir.exists():
        return []
    exts = {f".{e}" for e in SUPPORTED_FORMATS}
    files = [
        f for f in output_dir.iterdir() if f.is_file() and f.suffix.lower() in exts
    ]
    files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    return [str(f) for f in files]
