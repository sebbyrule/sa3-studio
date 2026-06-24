# Contributing to SA3 Studio

Thanks for your interest in improving SA3 Studio! This is a small, focused
project — contributions of all sizes are welcome.

## Getting set up

```bash
git clone https://github.com/sebastianmanczak/sa3-studio.git
cd sa3-studio
uv sync          # installs runtime deps + dev tools (pytest, ruff)
```

If you don't have an NVIDIA GPU, remove the `[tool.uv.sources]` block from
`pyproject.toml` before syncing so the CPU build of PyTorch is used.

## Before opening a pull request

```bash
uv run ruff check src tests      # lint must pass
uv run ruff format src tests     # (optional) auto-format
uv run pytest tests/test_config.py tests/test_output.py tests/test_audio_tools.py
```

The fast tests above run in seconds. The full suite
(`uv run pytest`) additionally exercises **real** Stable Audio 3 and Demucs
inference — it downloads model weights on first run and is much faster on a GPU.
Run it locally before submitting changes that touch `generation.py` or
`separation.py`.

## Project conventions

- **Style** — Ruff enforces formatting and linting (`E`, `F`, `I`, `UP`, `B`).
  Keep it green.
- **Type hints** — public functions are typed.
- **Docstrings** — every module and public function has one. Match the existing
  voice: explain *why*, not just *what*, where the logic is non-obvious.
- **Architecture** — read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) first;
  keep the UI (`ui/app.py`) thin and put real logic in the engine modules.
- **No new heavy dependencies** without discussion — startup and install size
  matter for a local app.

## Reporting bugs

Open an issue with your OS, GPU (if any), Python version, and the full error
output. For generation/separation problems, include the model name and the
relevant `config.yaml` settings.
