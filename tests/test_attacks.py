import os
import unittest

import numpy as np

import wmzoo


class AttackTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(13).integers(0, 256, (65, 97, 3), dtype=np.uint8)
        self.rgb.flags.writeable = False

    def test_chain_and_rng(self):
        x = self.rgb
        specs = ["hflip", {"name": "gaussian_noise", "sigma": 8}, "salt_pepper"]
        a = wmzoo.attack(x, specs, seed=77)
        np.testing.assert_array_equal(a, wmzoo.attack(x, specs, seed=77))
        self.assertFalse(np.array_equal(a, wmzoo.attack(x, specs, seed=78)))
        self.assertFalse(np.array_equal(a, wmzoo.attack(x, specs[::-1], seed=77)))
        expected = wmzoo.attack(x[:, ::-1], specs[1:], seed=77)
        np.testing.assert_array_equal(expected, a)
        self.assertEqual(specs[1], {"name": "gaussian_noise", "sigma": 8})
        self.assertFalse(np.shares_memory(wmzoo.attack(x, []), x))

    def test_units_and_reference(self):
        x = self.rgb
        orig = np.zeros_like(x)
        np.testing.assert_array_equal(wmzoo.attack(x, "dropout", keep=1, original=orig), x)
        np.testing.assert_array_equal(wmzoo.attack(x, "dropout", keep=0, original=orig), orig)
        np.testing.assert_array_equal(wmzoo.attack(x, "average", residual=x.astype(float)), orig)
        np.testing.assert_array_equal(wmzoo.attack(orig, "brightness_add", delta=.2), 51)
        self.assertTrue(np.all(wmzoo.attack(x, "posterize", bits=3) % 32 == 0))
        clipped = wmzoo.attack(orig, "gaussian_noise", sigma=10, seed=3)
        wrapped = wmzoo.attack(orig, "gaussian_noise", sigma=10, seed=3, wrap=True)
        self.assertLess(clipped.max(), 100)
        self.assertGreater(wrapped.max(), 200)

    def test_errors(self):
        for spec in ("unknown", {"name": "salt_pepper", "p": 1.1}, {"name": "gaussian_noise", "sigma": -1},
                     {"name": "dropout", "original": self.rgb[:1]}, {"name": "posterize", "bits": 0}):
            with self.assertRaises(ValueError):
                wmzoo.attack(self.rgb, spec)
        with self.assertRaises(ValueError):
            wmzoo.attack(self.rgb.astype(float), "identity")
        with self.assertRaises(TypeError):
            wmzoo.attack(self.rgb, ["jpeg"], quality=42)
        with self.assertRaises(TypeError):
            wmzoo.attack(self.rgb, {"name": "gaussian_noise", "typo": 3})
        with self.assertRaises(ValueError):
            wmzoo.attack_preset("hidden")
        with self.assertRaises(ValueError):
            wmzoo.attack_preset("wrong")

    def test_preset_isolation(self):
        cases = wmzoo.attack_preset("quick")
        cases[1]["quality"] = 1
        self.assertEqual(wmzoo.attack_preset("quick")[1]["quality"], 50)
        for name in wmzoo.list_presets():
            tests = wmzoo.attack_preset(name, original=self.rgb)
            self.assertEqual(tests[0], {"name": "identity"})
            self.assertTrue({t["name"] for t in tests} <= set(wmzoo.list_attacks()))

    @unittest.skipUnless(os.getenv("WMZOO_TEST_ATTACKS"), "Install the attacks extra")
    def test_image_operators(self):
        for name in wmzoo.list_attacks():
            if name in ("dropout", "average", "regeneration", "vae", "h264", "h264rgb", "h265", "mjpeg"):
                continue
            with self.subTest(name=name):
                y = wmzoo.attack(self.rgb, name, seed=7)
                self.assertEqual(y.dtype, np.uint8)
                self.assertEqual(y.shape, (32, 48, 3) if name == "resize" else self.rgb.shape)
                self.assertEqual(np.array_equal(y, self.rgb), name == "identity")
        for spec in ({"name":"resize", "scale":0}, {"name":"median_blur", "k":4},
                     {"name":"jpeg", "quality":120}, {"name":"perspective", "strength":2}):
            with self.assertRaises(ValueError):
                wmzoo.attack(self.rgb, spec)

    @unittest.skipUnless(os.getenv("WMZOO_TEST_ATTACKS"), "Install the attacks extra")
    def test_presets(self):
        for name in wmzoo.list_presets():
            for spec in wmzoo.attack_preset(name, original=self.rgb):
                if spec["name"] in ("h264", "h264rgb", "h265", "mjpeg") and not os.getenv("WMZOO_TEST_CODECS"):
                    continue
                with self.subTest(preset=name, op=spec["name"]):
                    a = wmzoo.attack(self.rgb, spec, seed=7)
                    b = wmzoo.attack(self.rgb, spec, seed=7)
                    np.testing.assert_array_equal(a, b)

    @unittest.skipUnless(os.getenv("WMZOO_TEST_CODECS"), "Install the codecs extra")
    def test_codecs(self):
        for name in ("mjpeg", "h264", "h264rgb", "h265"):
            with self.subTest(name=name):
                out = wmzoo.attack(self.rgb, name)
                self.assertEqual(out.shape, self.rgb.shape)
                self.assertFalse(np.array_equal(out, self.rgb))
