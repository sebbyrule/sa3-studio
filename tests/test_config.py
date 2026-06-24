"""Tests for config module."""

import tempfile
from pathlib import Path

import yaml

from sa3_studio.config import _load_config, get_output_dir


def test_load_defaults():
    """Config loads defaults when no file exists."""
    config = _load_config("/tmp/nonexistent_sa3_config.yaml")
    assert config["model"] == "auto"
    assert config["device"] == "auto"
    assert config["output_dir"] == "outputs"


def test_load_user_overrides():
    """User config overrides defaults."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump({"model": "medium", "demucs_model": "htdemucs_ft"}, f)
        f.flush()
        config = _load_config(f.name)
    assert config["model"] == "medium"
    assert config["demucs_model"] == "htdemucs_ft"


def test_get_output_dir_creates_directory():
    """Output dir is created if it doesn't exist."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Temporarily patch the config to use tmpdir
        import sa3_studio.config as cfg

        original = cfg._load_config

        def patched(path=None):
            return {"output_dir": str(Path(tmpdir) / "test_out")}

        cfg._load_config = patched
        try:
            output_path = get_output_dir()
            assert output_path.exists()
        finally:
            cfg._load_config = original
