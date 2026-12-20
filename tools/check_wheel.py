"""Test the installed wheel with an empty cache and no model downloads."""

import hashlib
import os
import tempfile
import tomllib
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

project = Path(__file__).resolve().parents[1] / "pyproject.toml"
assert version("deeptalk-asd") == tomllib.loads(project.read_text())["project"]["version"]
with tempfile.TemporaryDirectory() as tmp:
    os.environ.update(DEEPTALK_ASD_OFFLINE="1", DEEPTALK_ASD_CACHE_DIR=tmp)
    os.environ.pop("INSPIREFACE_RESOURCE_PATH", None)
    from deeptalk_asd import ASDDetectorFactory, model_manager

    expected = set(model_manager.DEFAULT_MODELS)
    assert {p.name for p in model_manager.BUNDLED_MODELS.iterdir()} == expected
    with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected download")):
        detector = ASDDetectorFactory().create()
        assert detector._speaker_detector.voice_extractor is not None
        assert detector.evaluate_with_identity(0, 1) == ({}, None)
    assert {p.name for p in Path(tmp).iterdir()} == expected
    for name in expected:
        digest = hashlib.sha256((Path(tmp) / name).read_bytes()).hexdigest()
        assert digest == model_manager.MODEL_REGISTRY[name]["sha256"], name
    print(f"Offline initialization verified with {len(expected)} bundled models")
