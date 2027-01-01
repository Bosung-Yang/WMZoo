import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import wmzoo


class CatalogTests(unittest.TestCase):
    def test_lightweight_import(self):
        subprocess.run([sys.executable, "-c", """
import sys
import wmzoo
assert wmzoo.list_models()
assert not {'torch', 'diffusers', 'imwatermark', 'cv2', 'videoseal'} & sys.modules.keys()
"""], check=True)

    def test_catalog(self):
        names = wmzoo.list_models()
        self.assertEqual(names, wmzoo.list_models("posthoc") + wmzoo.list_models("generative"))
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(wmzoo.model_info(" HiDDeN ").nbits, 48)
        self.assertEqual(wmzoo.model_info("treering").nbits, 0)
        with self.assertRaisesRegex(ValueError, "videoseal"):
            wmzoo.load("videseal")
        with self.assertRaises(ValueError):
            wmzoo.list_models("typo")

    def test_messages(self):
        model = wmzoo.WatermarkMethod()
        self.assertIsNone(model.random_message())
        model.nbits = 32
        bits = model.random_message(4)
        np.testing.assert_array_equal(bits, model.random_message(4))
        self.assertEqual(bits.dtype, bool)
        result = wmzoo.Detection(bits=bits)
        self.assertEqual(result.bit_accuracy(bits), 1.0)
        self.assertEqual(result.bit_accuracy(~bits), 0.0)
        for invalid in (bits[:1], bits[None], np.full(32, 2)):
            with self.assertRaises(ValueError):
                result.bit_accuracy(invalid)
        with self.assertRaises(ValueError):
            wmzoo.Detection(score=0.1).bit_accuracy(bits)

    def test_seal_routing(self):
        with patch("wmzoo.posthoc_videoseal.VideoSealFamily") as family:
            for name in wmzoo.list_models("posthoc"):
                if wmzoo.model_info(name).extra == "seal":
                    wmzoo.load(name, device="cpu", scaling_w=0.4)
                    family.assert_called_with(name, device="cpu", scaling_w=0.4)

    def test_no_implicit_clone(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "WMZOO_VIDEOSEAL_DIR"):
                wmzoo.load("hidden", repo_dir=directory)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_missing_extra(self):
        with patch.dict(sys.modules, {"imwatermark": None, "wmzoo.invisible": None}):
            with self.assertRaisesRegex(ModuleNotFoundError, r"\[dwt\]"):
                wmzoo.load("dwtdct")


class RoundTripTests(unittest.TestCase):
    def test_requested_models(self):
        # Enable explicitly so the default suite never downloads weights.
        names = os.getenv("WMZOO_TEST_MODELS", "")
        if not names:
            self.skipTest("Set WMZOO_TEST_MODELS to comma-separated post-hoc model IDs")
        image = np.random.default_rng(42).integers(40, 210, (256, 256, 3), dtype=np.uint8)
        for name in names.split(","):
            with self.subTest(name=name):
                model = wmzoo.load(name, device="cpu")
                self.assertEqual(model.nbits, wmzoo.model_info(name).nbits)
                msg = model.random_message(seed=1)
                marked = model.embed(image, msg)
                self.assertEqual(marked.shape, image.shape)
                self.assertEqual(marked.dtype, np.uint8)
                self.assertFalse(np.array_equal(marked, image))
                result = model.detect(marked)
                if msg is None:
                    self.assertIsNone(result.bits)
                    self.assertTrue(np.isfinite(result.score))
                else:
                    self.assertEqual(result.bits.shape, msg.shape)
                if os.getenv("WMZOO_TEST_ATTACKS"):
                    received = wmzoo.attack(marked, [{"name": "jpeg", "quality": 70},
                                                    {"name": "gaussian_noise", "sigma": 2}], seed=1)
                    after = model.detect(received)
                    if msg is None:
                        self.assertTrue(np.isfinite(after.score))
                    else:
                        self.assertEqual(after.bits.shape, msg.shape)
                if name in ("dwtdct", "dwtdctsvd", "rivagan"):
                    self.assertGreater(result.bit_accuracy(msg), 0.8)
                with self.assertRaises(ValueError):
                    model.embed(image, [1] if msg is None else msg[:-1])
                with self.assertRaises(ValueError):
                    model.detect(image.astype(float))
