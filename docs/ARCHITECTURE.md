# Architecture

SA3 Studio is a small Python application: a thin **Gradio UI** on top of three
**model/engine wrappers** and a set of **audio utilities**. State is kept simple —
models are cached as module-level singletons, and all output is written to a local
`outputs/` directory. There is no database and no server-side session state beyond
Gradio's own.

## Component map

```
                         ┌──────────────────────────────┐
                         │        ui/app.py (Gradio)     │
                         │  Generate · Edit · Stems ·    │
                         │  History  +  event handlers   │
                         └───────┬───────────────┬───────┘
            generate / edit      │               │   separate / remix / midi
                                 ▼               ▼
                  ┌────────────────────┐   ┌────────────────────┐
                  │   generation.py    │   │   separation.py    │
                  │  Stable Audio 3    │   │  Demucs (low-level │
                  │  singleton + gen   │   │  pretrained/apply) │
                  └─────────┬──────────┘   └─────────┬──────────┘
                            │                        │
                            ▼                        ▼
                  ┌────────────────────────────────────────────┐
                  │                 output.py                    │
                  │  save audio/stems · ZIP · metadata sidecars  │
                  └────────────────────────────────────────────┘
                            ▲
                            │  loops · BPM/key · audio→MIDI
                  ┌────────────────────┐
                  │   audio_tools.py   │
                  └────────────────────┘

        config.py  ──  read by every engine (model, device, paths, precision)
```

## Modules

### `config.py`
Loads `config.yaml` (cached via `lru_cache`) and resolves hardware-dependent
defaults. `"auto"` values are resolved at call time: `get_model_name()` →
`medium` on CUDA else `small-music`; `get_device()` → `cuda`/`mps`/`cpu`;
`get_model_half()` → fp16 on CUDA. `configure_hf_cache()` optionally redirects the
Hugging Face cache before any model loads.

### `generation.py`
Wraps `StableAudioModel`. The model is a module-level singleton keyed by name, so
switching models in the UI unloads and lazily reloads. Key details:

- **Seeds** are resolved up front (`resolve_seed`): `-1` becomes a concrete random
  seed that is returned to the caller, so any result is reproducible.
- **Return shape**: `StableAudioModel.generate()` returns a 3D
  `(batch, channels, samples)` tensor; `_to_2d` squeezes it to `(channels, samples)`.
- Functions: `generate_text_to_audio`, `generate_variations` (loops over
  consecutive seeds), `generate_audio_to_audio`, `generate_inpaint`,
  `generate_continuation` (continuation implemented as tail inpainting).
- Each returns `(sample_rate, tensor, seed)`.

### `separation.py`
Wraps Demucs using its **low-level modules** (`pretrained.get_model`,
`apply.apply_model`, `audio`) rather than the optional `demucs.api` module, which
is not present in every Demucs build. `DemucsSeparator` reproduces the only surface
the app needs (`separate_audio_file`, `.samplerate`) and:

- normalizes/denormalizes audio exactly as the Demucs CLI does;
- clamps the configured segment to the model's max (transformer models like
  `htdemucs` have a fixed ~7.8 s training segment and crash if exceeded);
- supports 2-stem mode (target + summed accompaniment).

### `output.py`
Persistence helpers: `save_audio` (wav/flac via torchaudio, mp3 via Demucs with a
WAV fallback), `save_stems`, `package_as_zip`, `unique_output_path` (timestamped,
collision-free names), and JSON `*_sidecar` read/write so every output records the
prompt, seed, and parameters that produced it. `list_outputs` powers the History tab.

### `audio_tools.py`
Pure post-processing, model-free:

- `make_seamless_loop` — equal-power crossfade of the tail into the head.
- `analyze_audio` — tempo (librosa beat tracking) + key (Krumhansl-Schmuckler).
- `audio_to_midi` — monophonic transcription via librosa `pyin` → `pretty_midi`
  (best on a single separated stem such as bass or vocals).

### `ui/app.py`
Builds the Gradio `Blocks` app and wires events. Handlers convert between Gradio's
numpy audio format and float `(channels, samples)` tensors (`_from_gradio_audio` /
`_to_gradio_audio`), call the engines, persist results, and return Gradio updates.
Separated stems are held in a `gr.State` so the Remix Studio, karaoke export, and
MIDI conversion can reuse them without re-running separation.

## Data flow (a generation request)

1. `on_generate` validates input and calls `generate_variations`.
2. For each variation: optional `make_seamless_loop`, optional `analyze_audio`.
3. `unique_output_path` → `save_audio` → `write_metadata_sidecar`.
4. Tensors are converted to Gradio audio tuples and returned alongside the seeds,
   downloadable files, and a status line.

## Design choices

- **Singletons over a model manager** — the app is single-user and local; caching
  models in module globals is the simplest thing that works and matches SA3's own
  `run_gradio.py`.
- **Low-level Demucs** — avoids depending on an optional high-level module and
  gives explicit control over normalization and segmenting.
- **Sidecar metadata** — keeps outputs self-describing without a database.
- **Everything local** — no network calls beyond first-run weight downloads.
```
