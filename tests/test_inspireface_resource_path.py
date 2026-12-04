import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from deeptalk_asd import model_manager
from deeptalk_asd.face_detector import inspireface_detector as detector


class InspireFaceResourcePathTests(unittest.TestCase):
    def test_source_checkout_uses_bundled_resource(self):
        expected = Path(__file__).resolve().parents[1] / "weights" / "Pikachu"
        with patch.dict(os.environ, {"INSPIREFACE_RESOURCE_PATH": ""}), patch.object(
            model_manager, "ensure_model", side_effect=AssertionError("unexpected cache lookup")
        ):
            self.assertEqual(detector._resolve_inspireface_resource_path(), str(expected))

    def test_installed_package_uses_model_manager(self):
        with TemporaryDirectory() as directory:
            module = Path(directory) / "site-packages/deeptalk_asd/face_detector/inspireface_detector.py"
            cached = Path(directory) / "cache/Pikachu"
            with patch.object(detector, "__file__", str(module)), patch.dict(
                os.environ, {"INSPIREFACE_RESOURCE_PATH": ""}
            ), patch.object(model_manager, "ensure_model", return_value=cached) as resolve:
                self.assertEqual(detector._resolve_inspireface_resource_path(), str(cached))
                resolve.assert_called_once_with("Pikachu")
