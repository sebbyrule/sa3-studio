"""Entry point for SA3 Studio — launches the Gradio UI."""

import logging


def _quiet_torch_compile() -> None:
    """Make torch.compile failures non-fatal and silent.

    SA3 uses flex-attention, which torch tries to compile via Inductor/Triton.
    When Triton isn't installed (no compatible Windows build for torch 2.7), the
    compile fails noisily but PyTorch falls back to eager — which works fine.
    Suppress the failure and its multi-screen traceback.
    """
    try:
        import torch._dynamo

        torch._dynamo.config.suppress_errors = True
    except Exception:
        pass
    logging.getLogger("torch._dynamo").setLevel(logging.ERROR)
    logging.getLogger("torch._inductor").setLevel(logging.ERROR)


_quiet_torch_compile()

# Configure the HF cache directory before importing anything that may load
# models, so HF_HUB_CACHE is in place first.
from sa3_studio.config import configure_hf_cache  # noqa: E402

configure_hf_cache()

from sa3_studio.ui.app import build_app  # noqa: E402 — must follow configure_hf_cache()


def main():
    app = build_app()
    print("SA3 Studio starting...")
    print("Open the local URL in your browser.")
    app.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
