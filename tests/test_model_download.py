import hashlib
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from deeptalk_asd import model_manager


class ModelDownloadTests(unittest.TestCase):
    def test_verified_download_reuse_and_failed_replacement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "remote.onnx"
            source.write_bytes(b"model")
            cache = root / "cache"
            name = "audio_frontend.onnx"
            metadata = {
                "url": source.as_uri(),
                "sha256": hashlib.sha256(b"model").hexdigest(),
            }
            with patch.dict(model_manager.MODEL_REGISTRY, {name: metadata}), patch.dict(
                os.environ, DEEPTALK_ASD_OFFLINE=""
            ):
                model = model_manager.ensure_model(name, cache)
                self.assertEqual(model.read_bytes(), b"model")
                source.write_bytes(b"invalid")
                with patch.dict(os.environ, DEEPTALK_ASD_OFFLINE="1"):
                    self.assertEqual(model_manager.ensure_model(name, cache), model)
                model.write_bytes(b"previous")
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    model_manager.ensure_model(name, cache)
                self.assertEqual(model.read_bytes(), b"previous")
                self.assertEqual(list(cache.iterdir()), [model])
