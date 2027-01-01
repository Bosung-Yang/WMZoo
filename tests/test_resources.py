"""Offline catalog, file integrity and explicit-download tests."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import wmzoo
from wmzoo import fetch
from wmzoo._resources import METHODS, Resources


class Response(BytesIO):
    def geturl(self):
        return "https://example.org/file"


class FileTests(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(len(wmzoo.list_models("posthoc")), 25)
        self.assertEqual(len(wmzoo.list_models("generative")), 3)
        expected = {"pixelseal_cat_t1": 128, "pixelseal_cat_t2": 128,
                    "hidden30": 30, "fin_jpeg": 64, "maskwm_d32": 32,
                    "stega_stamp": 100, "dwsf": 30, "pimog": 30, "arwgan": 30,
                    "robust_wide": 64, "sepmark_c128": 128, "dct_marker": 100,
                    "dft_circle": 0, "dwt_svm": 512}
        self.assertEqual({n: wmzoo.model_info(n).nbits for n in METHODS}, expected)
        manifest = json.loads(Path(wmzoo.__file__).with_name("_files.json").read_text())
        selected = set()
        for name in METHODS:
            group = Resources(name)
            self.assertTrue(group.files)
            for item in group.files.values():
                self.assertGreater(item["bytes"], 0)
                self.assertTrue(item["url"].startswith("https://"))
                selected.add(item["url"])
                self.assertRegex(item.get("sha256", item.get("tensors_sha256", "")), "^[0-9a-f]{64}$")
                if item["url"].endswith(".py"):
                    self.assertIn("sha256", item)
        self.assertEqual(selected, {spec["url"] for spec in manifest.values()})
        self.assertEqual(len(manifest), len(selected))

    def test_preview_no_disk_or_network(self):
        with TemporaryDirectory() as d, patch.object(fetch, "urlopen") as request:
            output = StringIO()
            with redirect_stdout(output):
                fetch.main(["pixelseal_cat_t1", "pixelseal_cat_t2", "--cache-dir", d])
            self.assertIn("5 files", output.getvalue())
            request.assert_not_called()
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_valid_file_and_cache_reuse(self):
        with TemporaryDirectory() as d:
            r = Resources("dct_marker", d)
            data = b"verified"
            r.files = {"demo.py": dict(url="https://example.org/file", bytes=len(data),
                                       sha256=sha256(data).hexdigest())}
            with patch.object(fetch, "urlopen", return_value=Response(data)) as request:
                fetch._fetch(r, "demo.py")
                fetch._fetch(r, "demo.py")
                self.assertEqual(request.call_count, 1)
            self.assertEqual(r.path("demo.py").read_bytes(), data)

    def test_bad_download_does_not_publish_partial_files(self):
        with TemporaryDirectory() as d:
            r = Resources("dft_circle", d)
            key, = r.files
            size = r.files[key]["bytes"]
            for n in (size - 1, size, size + 1):
                with patch.object(fetch, "urlopen", return_value=Response(b"x" * n)):
                    with self.assertRaises(ValueError):
                        fetch._fetch(r, key)
                self.assertEqual(list(r.root.iterdir()), [])

    def test_changed_source_is_never_executed_or_overwritten(self):
        with TemporaryDirectory() as d, patch.object(fetch, "urlopen") as request:
            r = Resources("dft_circle", d)
            key, = r.files
            with self.assertRaisesRegex(FileNotFoundError, "wmzoo.fetch dft_circle"):
                wmzoo.load("dft_circle", cache_dir=d)
            r.root.mkdir(parents=True)
            bad = b"raise SystemExit".ljust(r.files[key]["bytes"])
            (r.root / key).write_bytes(bad)
            with self.assertRaises(ValueError):
                wmzoo.load("dft_circle", cache_dir=d)
            with self.assertRaises(ValueError):
                fetch._fetch(r, key)
            self.assertEqual((r.root / key).read_bytes(), bad)
            request.assert_not_called()

    def test_device_and_key_errors(self):
        for name in ("dct_marker", "dwt_svm", "dft_circle", "stega_stamp"):
            with self.assertRaisesRegex(ValueError, "cpu"):
                wmzoo.load(name, device="cuda")
        for key in ([1, 0], [2] * 200, [1] * 200):
            with self.assertRaises(ValueError):
                wmzoo.load("dft_circle", key=key)


class PlacementTests(unittest.TestCase):
    def test_dwsf_keeps_localization_regions_separate(self):
        try:
            from wmzoo.posthoc_dwsf import _locations
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            self.skipTest("Install the neural extra")
        for height, width in [(128, 128), (149, 817), (256, 256), (512, 512), (641, 480), (2048, 2048)]:
            for seed in range(5):
                regions = list(_locations(height, width, seed))
                self.assertEqual(regions, list(_locations(height, width, seed)))
                self.assertTrue(1 <= len(regions) <= 20)
                if height == width == 512:
                    self.assertEqual(len(regions), 4)
                for i, (y, x) in enumerate(regions):
                    for axis, size in ((y, height), (x, width)):
                        self.assertTrue(0 <= axis.start < axis.stop <= size)
                        self.assertEqual(axis.stop - axis.start, 128)
                    for prev_y, prev_x in regions[:i]:
                        gap = max(y.start - prev_y.stop, prev_y.start - y.stop,
                                  x.start - prev_x.stop, prev_x.start - x.stop)
                        self.assertGreaterEqual(gap, 32)
        with self.assertRaises(ValueError):
            list(_locations(256, 127, 0))
