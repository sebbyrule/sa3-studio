"""Gradio UI for SA3 Studio."""

import json
import os
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torchaudio

from sa3_studio import generation
from sa3_studio.audio_tools import analyze_audio, audio_to_midi, make_seamless_loop
from sa3_studio.config import (
    get_device,
    get_model_name,
    get_output_dir,
    get_output_format,
)
from sa3_studio.generation import (
    generate_audio_to_audio,
    generate_continuation,
    generate_inpaint,
    generate_variations,
)
from sa3_studio.output import (
    list_outputs,
    package_as_zip,
    read_metadata_sidecar,
    save_audio,
    save_stems,
    unique_output_path,
    write_metadata_sidecar,
)
from sa3_studio.separation import separate_stems, separate_two_stems

MAX_VARIATIONS = 4
STEM_NAMES = ["vocals", "drums", "bass", "other"]

# Quick-start prompt presets (label -> prompt text).
PROMPT_PRESETS = {
    "— none —": "",
    "Synthwave": "A dreamy 80s synthwave track, pulsing analog bass, lush ethereal pads, gated reverb drums, nostalgic and cinematic",
    "Lo-fi hip hop": "Chill lo-fi hip hop beat, dusty vinyl crackle, mellow Rhodes piano, laid-back boom-bap drums, warm and relaxed",
    "Cinematic orchestral": "Epic cinematic orchestral score, soaring strings, powerful brass, thunderous percussion, dramatic and uplifting",
    "Techno": "Driving peak-time techno, relentless four-on-the-floor kick, hypnotic acid bassline, industrial textures, dark club energy",
    "Acoustic folk": "Gentle acoustic folk, fingerpicked steel-string guitar, soft warm vocals harmony, intimate and organic",
    "Ambient": "Slow evolving ambient soundscape, deep drones, shimmering textures, distant field recordings, peaceful and meditative",
}


# --------------------------------------------------------------------------- #
# Audio <-> Gradio conversion helpers
# --------------------------------------------------------------------------- #
def _from_gradio_audio(audio_np: np.ndarray) -> torch.Tensor:
    """Convert a Gradio numpy audio array to a float (channels, samples) tensor."""
    arr = np.asarray(audio_np)
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    else:
        arr = arr.astype(np.float32)
    tensor = torch.from_numpy(arr)
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)  # (samples,) -> (1, samples)
    else:
        tensor = tensor.t().contiguous()  # (samples, channels) -> (channels, samples)
    return tensor


def _to_gradio_audio(sr: int, tensor: torch.Tensor) -> tuple[int, np.ndarray]:
    """Convert a float (channels, samples) tensor to a Gradio (sr, array) tuple."""
    arr = tensor.detach().cpu()
    if arr.dim() == 3:
        arr = arr[0]
    arr = arr.numpy()
    if arr.ndim == 2:
        arr = arr.T  # (channels, samples) -> (samples, channels)
    return (sr, arr)


# --------------------------------------------------------------------------- #
# Status helpers
# --------------------------------------------------------------------------- #
def _loaded_model() -> str:
    """Name of the loaded model, or the configured default if none is loaded yet."""
    return generation.get_loaded_model_name() or get_model_name()


def gpu_status() -> str:
    """Return a one-line device + VRAM usage summary."""
    model = _loaded_model()
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        used = (total - free) / 1e9
        name = torch.cuda.get_device_name(0)
        return f"**Model:** {model}  |  **{name}** — VRAM {used:.1f} / {total / 1e9:.1f} GB"
    return f"**Model:** {model}  |  **Device:** {get_device()}"


def _new_filepath(prompt: str, fmt: str, prefix: str = "") -> Path:
    # Timestamped + collision-checked so repeat prompts never overwrite outputs.
    return unique_output_path(get_output_dir(), prompt, fmt, prefix=prefix)


# --------------------------------------------------------------------------- #
# Generate
# --------------------------------------------------------------------------- #
def on_generate(
    prompt: str,
    duration: float,
    negative_prompt: str,
    seed: int,
    steps: int,
    cfg_scale: float,
    n_variations: int,
    fmt: str,
    loopable: bool,
    crossfade: float,
    analyze: bool,
    progress=gr.Progress(),  # noqa: B008 — Gradio's documented progress-injection pattern
):
    """Handle text-to-audio generation (variations, seamless loop, analysis)."""
    empty = [None] * MAX_VARIATIONS
    if not prompt.strip():
        return (*empty, "", [], "Please enter a prompt.")

    n = int(max(1, min(MAX_VARIATIONS, n_variations)))
    results = generate_variations(
        prompt=prompt,
        n=n,
        duration=duration,
        negative_prompt=negative_prompt or None,
        seed=int(seed),
        steps=int(steps),
        cfg_scale=cfg_scale,
        progress=progress,
    )

    audios = []
    files = []
    notes = []
    for sr, audio, used_seed in results:
        if loopable:
            audio = make_seamless_loop(audio, sr, crossfade_seconds=crossfade)

        analysis = analyze_audio(audio, sr) if analyze else {}

        suffix = f"_seed{used_seed}" if n > 1 else ""
        if loopable:
            suffix += "_loop"
        filepath = _new_filepath(f"{prompt}{suffix}", fmt)
        saved = save_audio(audio, sr, str(filepath), fmt=fmt)
        write_metadata_sidecar(
            saved,
            {
                "type": "generate",
                "prompt": prompt,
                "negative_prompt": negative_prompt or "",
                "duration": duration,
                "steps": int(steps),
                "cfg_scale": cfg_scale,
                "seed": used_seed,
                "loopable": bool(loopable),
                "model": _loaded_model(),
                **analysis,
            },
        )
        audios.append(_to_gradio_audio(sr, audio))
        files.append(saved)
        label = f"seed {used_seed}"
        if analysis:
            label += f" · {analysis.get('bpm', 0)} BPM · {analysis.get('key', '?')}"
        notes.append(label)

    while len(audios) < MAX_VARIATIONS:
        audios.append(None)

    info_text = " | ".join(notes)
    loop_note = " (looped)" if loopable else ""
    status = f"Generated {n} track(s){loop_note}. {info_text}"
    return (*audios, info_text, files, status)


# --------------------------------------------------------------------------- #
# Edit
# --------------------------------------------------------------------------- #
def on_edit(
    audio_input,
    prompt: str,
    mode: str,
    init_noise_level: float,
    mask_start: float,
    mask_end: float,
    extend_seconds: float,
    duration: float,
    seed: int,
    steps: int,
    cfg_scale: float,
    fmt: str,
):
    """Handle audio-to-audio editing, inpainting, or continuation."""
    if audio_input is None:
        return None, "", None, "Please upload an audio file first."
    if not prompt.strip():
        return None, "", None, "Please enter a prompt."

    sr_in, audio_np = audio_input
    init_tuple = (sr_in, _from_gradio_audio(audio_np))

    if mode == "audio-to-audio":
        sr_out, audio_out, used_seed = generate_audio_to_audio(
            init_tuple,
            prompt,
            init_noise_level=init_noise_level,
            duration=duration,
            seed=int(seed),
            steps=int(steps),
            cfg_scale=cfg_scale,
        )
    elif mode == "inpainting":
        if mask_start >= mask_end:
            return None, "", None, "Mask start must be less than mask end."
        sr_out, audio_out, used_seed = generate_inpaint(
            init_tuple,
            mask_start,
            mask_end,
            prompt,
            duration=duration,
            seed=int(seed),
            steps=int(steps),
            cfg_scale=cfg_scale,
        )
    elif mode == "continuation":
        sr_out, audio_out, used_seed = generate_continuation(
            init_tuple,
            prompt,
            extend_seconds=extend_seconds,
            seed=int(seed),
            steps=int(steps),
            cfg_scale=cfg_scale,
        )
    else:
        return None, "", None, f"Unknown mode: {mode}"

    filepath = _new_filepath(prompt, fmt, prefix="edited_")
    saved = save_audio(audio_out, sr_out, str(filepath), fmt=fmt)
    write_metadata_sidecar(
        saved,
        {
            "type": f"edit:{mode}",
            "prompt": prompt,
            "seed": used_seed,
            "steps": int(steps),
            "cfg_scale": cfg_scale,
            "model": _loaded_model(),
        },
    )
    return (
        _to_gradio_audio(sr_out, audio_out),
        str(used_seed),
        saved,
        f"Edit ({mode}) saved — seed: {used_seed}.",
    )


# --------------------------------------------------------------------------- #
# Stems
# --------------------------------------------------------------------------- #
def on_separate(audio_input, file_select: str, stem_type: str, fmt: str):
    """Separate audio into stems. Returns 4 stem audios, status, ZIP, and state."""
    empty = (None, None, None, None)

    temp_path = None
    if file_select:
        source_path = file_select
    elif audio_input is not None:
        sr_in, audio_np = audio_input
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            torchaudio.save(f.name, _from_gradio_audio(audio_np), sr_in)
            temp_path = f.name
        source_path = temp_path
    else:
        return (*empty, "Please upload or select an audio file.", None, {})

    try:
        if stem_type == "4-stem":
            stems = separate_stems(source_path)
            order = STEM_NAMES
        else:
            stems = separate_two_stems(source_path, target="vocals")
            order = ["vocals", "accompaniment"]

        output_dir = get_output_dir() / "stems"
        base_name = Path(source_path).stem
        save_stems(stems, base_name, output_dir, fmt=fmt)

        zip_path = str(output_dir.parent / f"{base_name}_stems.zip")
        package_as_zip(output_dir, zip_path)

        results = []
        for stem in order:
            if stem in stems:
                sr_s, tensor_s = stems[stem]
                results.append(_to_gradio_audio(sr_s, tensor_s))
            else:
                results.append(None)
        while len(results) < 4:
            results.append(None)

        # State for the remix studio: keep tensors keyed by stem name.
        state = {name: (sr, tensor) for name, (sr, tensor) in stems.items()}
        status = f"Separated into {len(stems)} stems — ZIP: {zip_path}"
        return (*results, status, zip_path, state)
    finally:
        if temp_path is not None:
            os.unlink(temp_path)


def on_render_mix(stems_state, fmt, *gains_and_mutes):
    """Re-mix separated stems with per-stem gain and mute, then export."""
    if not stems_state:
        return None, None, "Separate a track first, then remix."

    n = len(STEM_NAMES)
    gains = gains_and_mutes[:n]
    mutes = gains_and_mutes[n:]

    mix = None
    sr = None
    for name, gain, muted in zip(STEM_NAMES, gains, mutes, strict=False):
        if name not in stems_state or muted:
            continue
        stem_sr, tensor = stems_state[name]
        sr = stem_sr
        contribution = tensor.detach().cpu().float() * float(gain)
        mix = contribution if mix is None else mix + contribution

    if mix is None:
        return None, None, "All stems are muted — nothing to render."

    peak = mix.abs().max()
    if peak > 1.0:
        mix = mix / peak  # prevent clipping after summing

    filepath = get_output_dir() / "stems" / f"remix.{fmt}"
    saved = save_audio(mix, sr, str(filepath), fmt=fmt)
    return _to_gradio_audio(sr, mix), saved, f"Remix rendered — saved to {saved}"


def _sum_stems(stems_state, names):
    """Sum the named stems into one (sr, tensor), normalized to avoid clipping."""
    mix = None
    sr = None
    for name in names:
        if name in stems_state:
            sr, tensor = stems_state[name]
            tensor = tensor.detach().cpu().float()
            mix = tensor if mix is None else mix + tensor
    if mix is not None:
        peak = mix.abs().max()
        if peak > 1.0:
            mix = mix / peak
    return sr, mix


def on_export_instrumental(stems_state, fmt):
    """Export an instrumental (all stems except vocals) — karaoke backing track."""
    if not stems_state:
        return None, None, "Separate a track first."
    names = [n for n in stems_state if n != "vocals"]
    sr, mix = _sum_stems(stems_state, names)
    if mix is None:
        return None, None, "No non-vocal stems available."
    path = unique_output_path(get_output_dir() / "stems", "instrumental", fmt)
    saved = save_audio(mix, sr, str(path), fmt=fmt)
    return _to_gradio_audio(sr, mix), saved, f"Instrumental saved → {saved}"


def on_export_vocals(stems_state, fmt):
    """Export the isolated vocals stem (acapella)."""
    if not stems_state or "vocals" not in stems_state:
        return None, None, "No vocals stem available (run separation first)."
    sr, tensor = stems_state["vocals"]
    path = unique_output_path(get_output_dir() / "stems", "vocals_acapella", fmt)
    saved = save_audio(tensor, sr, str(path), fmt=fmt)
    return _to_gradio_audio(sr, tensor), saved, f"Vocals saved → {saved}"


def on_stem_to_midi(stems_state, stem_choice):
    """Transcribe a separated stem to a MIDI file (monophonic)."""
    if not stems_state:
        return None, "Separate a track first."
    if stem_choice not in stems_state:
        return None, f"Stem '{stem_choice}' not available — separate first."
    sr, tensor = stems_state[stem_choice]
    path = unique_output_path(get_output_dir() / "stems", f"{stem_choice}_midi", "mid")
    result = audio_to_midi(tensor, sr, str(path))
    if result is None:
        return None, f"No clear notes found in '{stem_choice}'. Try bass or vocals."
    return result, f"MIDI written for '{stem_choice}' → {result}"


# --------------------------------------------------------------------------- #
# History
# --------------------------------------------------------------------------- #
def refresh_history():
    return gr.update(choices=list_outputs(get_output_dir()))


def load_history(path: str):
    if not path or not Path(path).exists():
        return None, "Select a file to load."
    wav, sr = torchaudio.load(path)
    meta = read_metadata_sidecar(path)
    meta_text = json.dumps(meta, indent=2) if meta else "(no metadata sidecar)"
    return _to_gradio_audio(sr, wav), meta_text


# --------------------------------------------------------------------------- #
# Model switching
# --------------------------------------------------------------------------- #
def on_switch_model(name: str):
    generation.set_active_model(name)
    return gpu_status()


def build_app() -> gr.Blocks:
    """Build and return the Gradio Blocks app."""
    default_fmt = get_output_format()

    with gr.Blocks(title="SA3 Studio", theme=gr.themes.Soft()) as app:
        gr.Markdown("# 🎵 SA3 Studio")
        with gr.Row():
            model_dd = gr.Dropdown(
                ["auto", "small-music", "medium"],
                value="auto",
                label="Model",
                scale=1,
            )
            status_md = gr.Markdown(gpu_status())
            refresh_status_btn = gr.Button("🔄 Refresh", scale=0)

        # Shared state
        stems_state = gr.State({})

        with gr.Tabs() as tabs:
            # === TAB 1: Generate ===
            with gr.Tab("🎤 Generate", id="generate"):
                with gr.Row():
                    with gr.Column(scale=2):
                        gen_preset = gr.Dropdown(
                            list(PROMPT_PRESETS.keys()),
                            value="— none —",
                            label="Preset (fills the prompt)",
                        )
                        gen_prompt = gr.Textbox(
                            label="Prompt",
                            placeholder="A dreamy synthwave track with pulsing bass...",
                            lines=3,
                        )
                        neg_prompt_gen = gr.Textbox(
                            label="Negative Prompt (optional)",
                            placeholder="poor quality, static...",
                            lines=2,
                        )
                        with gr.Row():
                            gen_duration = gr.Slider(
                                5, 120, value=30, step=5, label="Duration (s)"
                            )
                            gen_variations = gr.Slider(
                                1, MAX_VARIATIONS, value=1, step=1, label="Variations"
                            )
                        with gr.Row():
                            gen_seed = gr.Number(
                                value=-1, label="Seed (-1=random)", precision=0
                            )
                            gen_steps = gr.Slider(1, 16, value=8, step=1, label="Steps")
                            gen_cfg = gr.Slider(
                                0.5, 10, value=1.0, step=0.5, label="CFG"
                            )
                        gen_fmt = gr.Radio(
                            ["wav", "flac", "mp3"], value=default_fmt, label="Format"
                        )
                        with gr.Row():
                            gen_loop = gr.Checkbox(
                                value=False, label="Make seamless loop"
                            )
                            gen_crossfade = gr.Slider(
                                0.1,
                                2.0,
                                value=0.5,
                                step=0.1,
                                label="Loop crossfade (s)",
                            )
                            gen_analyze = gr.Checkbox(
                                value=True, label="Detect BPM / key"
                            )
                        gen_btn = gr.Button("🎵 Generate", variant="primary")

                    with gr.Column(scale=1):
                        gen_outputs = [
                            gr.Audio(label=f"Output {i + 1}", type="numpy")
                            for i in range(MAX_VARIATIONS)
                        ]
                        gen_seed_out = gr.Textbox(
                            label="Result info (seed · BPM · key)", interactive=False
                        )
                        gen_files = gr.File(label="Download", file_count="multiple")
                        gen_status = gr.Textbox(label="Status", interactive=False)
                        with gr.Row():
                            gen_to_edit = gr.Button("➡️ Send to Edit")
                            gen_to_stems = gr.Button("➡️ Send to Stems")

            # === TAB 2: Edit ===
            with gr.Tab("✏️ Edit", id="edit"):
                with gr.Row():
                    with gr.Column(scale=2):
                        edit_audio_input = gr.Audio(
                            label="Upload Audio to Edit", type="numpy"
                        )
                        edit_mode = gr.Radio(
                            ["audio-to-audio", "inpainting", "continuation"],
                            value="audio-to-audio",
                            label="Edit Mode",
                        )
                        edit_prompt = gr.Textbox(
                            label="Prompt (describe the edit)",
                            placeholder="Transform to a bossa nova bassline...",
                            lines=2,
                        )
                        edit_noise = gr.Slider(
                            0.1,
                            1.0,
                            value=0.9,
                            step=0.05,
                            label="Init Noise Level (lower = more change)",
                        )
                        with gr.Row():
                            inpaint_start = gr.Slider(
                                0, 60, value=4, step=0.5, label="Inpaint Start (s)"
                            )
                            inpaint_end = gr.Slider(
                                0, 120, value=8, step=0.5, label="Inpaint End (s)"
                            )
                        edit_extend = gr.Slider(
                            1, 60, value=15, step=1, label="Continuation: extend by (s)"
                        )
                        with gr.Row():
                            edit_duration = gr.Slider(
                                5, 120, value=30, step=5, label="Output Duration (s)"
                            )
                            edit_seed = gr.Number(
                                value=-1, label="Seed (-1=random)", precision=0
                            )
                        with gr.Row():
                            edit_steps = gr.Slider(
                                1, 16, value=8, step=1, label="Steps"
                            )
                            edit_cfg = gr.Slider(
                                0.5, 10, value=1.0, step=0.5, label="CFG"
                            )
                        edit_fmt = gr.Radio(
                            ["wav", "flac", "mp3"], value=default_fmt, label="Format"
                        )
                        edit_btn = gr.Button("✏️ Edit", variant="primary")

                    with gr.Column(scale=1):
                        edit_output = gr.Audio(label="Edited Audio", type="numpy")
                        edit_seed_out = gr.Textbox(label="Seed used", interactive=False)
                        edit_file = gr.File(label="Download")
                        edit_status = gr.Textbox(label="Status", interactive=False)
                        edit_to_stems = gr.Button("➡️ Send to Stems")

            # === TAB 3: Stems ===
            with gr.Tab("🎛️ Stems", id="stems"):
                with gr.Row():
                    with gr.Column(scale=2):
                        stem_audio_input = gr.Audio(
                            label="Upload Audio or Select Generated Track", type="numpy"
                        )
                        stem_file_select = gr.Dropdown(
                            label="Or select a generated file",
                            choices=list_outputs(get_output_dir()),
                            allow_custom_value=True,
                        )
                        stem_type = gr.Radio(
                            ["4-stem", "2-stem"], value="4-stem", label="Stem Type"
                        )
                        stem_fmt = gr.Radio(
                            ["wav", "flac", "mp3"], value=default_fmt, label="Format"
                        )
                        stem_btn = gr.Button("🎛️ Separate Stems", variant="primary")
                        stem_zip = gr.File(label="Download stems (ZIP)")

                    with gr.Column(scale=1):
                        gr.Markdown("### Stem Outputs")
                        stem_outputs = [
                            gr.Audio(label=f"{s} Stem", type="numpy")
                            for s in STEM_NAMES
                        ]
                        stem_status = gr.Textbox(label="Status", interactive=False)

                gr.Markdown("### 🎚️ Remix Studio — adjust levels / mute, then render")
                with gr.Row():
                    remix_gains = []
                    remix_mutes = []
                    for s in STEM_NAMES:
                        with gr.Column():
                            remix_gains.append(
                                gr.Slider(0, 2, value=1.0, step=0.05, label=f"{s} gain")
                            )
                            remix_mutes.append(
                                gr.Checkbox(value=False, label=f"mute {s}")
                            )
                with gr.Row():
                    remix_btn = gr.Button("🎚️ Render Mix", variant="primary")
                    remix_output = gr.Audio(label="Remix", type="numpy")
                    remix_file = gr.File(label="Download remix")
                remix_status = gr.Textbox(label="Remix Status", interactive=False)

                gr.Markdown("### 🎤 Karaoke / Acapella — export from the stems above")
                with gr.Row():
                    karaoke_btn = gr.Button("🎹 Export Instrumental (no vocals)")
                    acapella_btn = gr.Button("🎤 Export Vocals only")
                    karaoke_output = gr.Audio(label="Result", type="numpy")
                    karaoke_file = gr.File(label="Download")
                karaoke_status = gr.Textbox(label="Status", interactive=False)

                gr.Markdown(
                    "### 🎼 Stem → MIDI — monophonic transcription "
                    "(best on **bass** or **vocals**)"
                )
                with gr.Row():
                    midi_stem = gr.Dropdown(
                        STEM_NAMES, value="bass", label="Stem to transcribe"
                    )
                    midi_btn = gr.Button("🎼 Convert to MIDI", variant="primary")
                    midi_file = gr.File(label="Download .mid")
                midi_status = gr.Textbox(label="MIDI Status", interactive=False)

            # === TAB 4: History ===
            with gr.Tab("🗂️ History", id="history"):
                with gr.Row():
                    hist_select = gr.Dropdown(
                        label="Output files (newest first)",
                        choices=list_outputs(get_output_dir()),
                    )
                    hist_refresh = gr.Button("🔄 Refresh", scale=0)
                hist_audio = gr.Audio(label="Preview", type="numpy")
                hist_meta = gr.Code(label="Metadata", language="json")
                with gr.Row():
                    hist_to_edit = gr.Button("➡️ Send to Edit")
                    hist_to_stems = gr.Button("➡️ Send to Stems")

        # === Event wiring ===
        refresh_status_btn.click(fn=gpu_status, outputs=status_md)
        model_dd.change(fn=on_switch_model, inputs=model_dd, outputs=status_md)

        gen_preset.change(
            fn=lambda p: PROMPT_PRESETS.get(p, ""),
            inputs=gen_preset,
            outputs=gen_prompt,
        )
        gen_btn.click(
            fn=on_generate,
            inputs=[
                gen_prompt,
                gen_duration,
                neg_prompt_gen,
                gen_seed,
                gen_steps,
                gen_cfg,
                gen_variations,
                gen_fmt,
                gen_loop,
                gen_crossfade,
                gen_analyze,
            ],
            outputs=[*gen_outputs, gen_seed_out, gen_files, gen_status],
        )

        edit_btn.click(
            fn=on_edit,
            inputs=[
                edit_audio_input,
                edit_prompt,
                edit_mode,
                edit_noise,
                inpaint_start,
                inpaint_end,
                edit_extend,
                edit_duration,
                edit_seed,
                edit_steps,
                edit_cfg,
                edit_fmt,
            ],
            outputs=[edit_output, edit_seed_out, edit_file, edit_status],
        )

        stem_btn.click(
            fn=on_separate,
            inputs=[stem_audio_input, stem_file_select, stem_type, stem_fmt],
            outputs=[*stem_outputs, stem_status, stem_zip, stems_state],
        )
        remix_btn.click(
            fn=on_render_mix,
            inputs=[stems_state, stem_fmt, *remix_gains, *remix_mutes],
            outputs=[remix_output, remix_file, remix_status],
        )
        karaoke_btn.click(
            fn=on_export_instrumental,
            inputs=[stems_state, stem_fmt],
            outputs=[karaoke_output, karaoke_file, karaoke_status],
        )
        acapella_btn.click(
            fn=on_export_vocals,
            inputs=[stems_state, stem_fmt],
            outputs=[karaoke_output, karaoke_file, karaoke_status],
        )
        midi_btn.click(
            fn=on_stem_to_midi,
            inputs=[stems_state, midi_stem],
            outputs=[midi_file, midi_status],
        )

        # Send-to routing (copy audio across tabs + switch tab)
        gen_to_edit.click(
            fn=lambda a: (a, gr.Tabs(selected="edit")),
            inputs=gen_outputs[0],
            outputs=[edit_audio_input, tabs],
        )
        gen_to_stems.click(
            fn=lambda a: (a, gr.Tabs(selected="stems")),
            inputs=gen_outputs[0],
            outputs=[stem_audio_input, tabs],
        )
        edit_to_stems.click(
            fn=lambda a: (a, gr.Tabs(selected="stems")),
            inputs=edit_output,
            outputs=[stem_audio_input, tabs],
        )

        # History
        hist_refresh.click(fn=refresh_history, outputs=hist_select)
        hist_select.change(
            fn=load_history, inputs=hist_select, outputs=[hist_audio, hist_meta]
        )
        hist_to_edit.click(
            fn=lambda a: (a, gr.Tabs(selected="edit")),
            inputs=hist_audio,
            outputs=[edit_audio_input, tabs],
        )
        hist_to_stems.click(
            fn=lambda a: (a, gr.Tabs(selected="stems")),
            inputs=hist_audio,
            outputs=[stem_audio_input, tabs],
        )

    return app


if __name__ == "__main__":
    app = build_app()
    app.launch(share=False)
