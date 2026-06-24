"""SA3 Studio — a Gradio app for music generation and stem separation.

Combines Stability AI's Stable Audio 3 (text-to-audio, audio-to-audio,
inpainting, continuation) with Meta's Demucs (stem separation), plus post-
processing utilities (seamless looping, BPM/key analysis, audio-to-MIDI).

Public sub-modules:
    config      — YAML config loading + hardware/model auto-detection.
    generation  — Stable Audio 3 wrappers (load + generate variants).
    separation  — Demucs stem separation (low-level API wrapper).
    output      — Saving audio/stems, ZIP packaging, metadata sidecars.
    audio_tools — Loops, BPM/key analysis, monophonic audio-to-MIDI.
    ui.app      — The Gradio Blocks interface and event handlers.
"""

__version__ = "0.1.0"
