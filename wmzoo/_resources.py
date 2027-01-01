"""Pinned resources for optional backends. Model loading is offline."""

import hashlib
import json
from pathlib import Path
from types import ModuleType

from .posthoc_videoseal import _home

# ID -> bits, cache directory, install extra
METHODS = {
    "pixelseal_cat_t1": (128, "cat", "cat"),
    "pixelseal_cat_t2": (128, "cat", "cat"),
    "hidden30": (30, "Hidden", "neural"),
    "maskwm_d32": (32, "MaskWM", "neural"),
    "fin_jpeg": (64, "FIN", "neural"),
    "pimog": (30, "PIMoG", "neural"),
    "stega_stamp": (100, "WAVES", "stamp"),
    "dwsf": (30, "DWSF", "neural"),
    "sepmark_c128": (128, "SepMark", "neural"),
    "robust_wide": (64, "RobustWide", "neural"),
    "arwgan": (30, "ARWGAN", "neural"),
    "dct_marker": (100, "WIBE", "signal"),
    "dft_circle": (0, "WIBE", "signal"),
    "dwt_svm": (512, "WIBE", "signal"),
}


def _sha256(file):
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _inference_state(file, expected):
    """Verify the inference tensors independently of optimizer and training state."""
    import torch

    obj = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
    if "model" in obj:
        state = {k: v for k, v in obj["model"].items() if not k.startswith("augmenter.")}
    else:
        state = {k: v for k, v in obj.items() if k.startswith(("encoder.", "decoder_C."))}
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(f"{key}|{value.dtype}|{tuple(value.shape)}\n".encode())
        digest.update(value.detach().contiguous().numpy().tobytes())
    if digest.hexdigest() != expected:
        raise ValueError(f"Inference weights do not match the expected model in {file}")
    return state


class Resources:
    def __init__(self, name, cache_dir=None):
        self.name = name
        self.root = Path(cache_dir).expanduser() if cache_dir else _home() / "weights"
        manifest = json.loads(Path(__file__).with_name("_files.json").read_text(encoding="utf-8"))
        group = METHODS[name][1]
        if group == "WIBE":
            group = f"WIBE/src/wibench/image/algorithms/{name}"
        self.root = self.root / group
        self.files = {key.removeprefix(group + "/"): spec for key, spec in manifest.items()
                      if key.startswith(group + "/")}
        if group == "cat":
            self.files.pop("t2.pth" if name.endswith("t1") else "t1.pth")

    def validate(self, key, path, *, downloaded=False):
        spec = self.files[key]
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Prepare the files with python -m wmzoo.fetch {self.name} --download"
            )
        if path.stat().st_size != spec["bytes"]:
            raise ValueError(f"Unexpected file size for {path}")
        expected = spec.get("sha256") or (spec.get("download_sha256") if downloaded else None)
        if expected and _sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
        if "tensors_sha256" in spec:
            return _inference_state(path, spec["tensors_sha256"])

    def path(self, key):
        path = self.root / key
        self.validate(key, path)
        return path

    def state(self):
        import torch

        key, = (k for k in self.files if k.endswith((".pt", ".pth", ".pyt", ".ckpt")))
        path = self.root / key
        state = self.validate(key, path)
        if state is not None:
            return state
        return torch.load(path, map_location="cpu", weights_only=True, mmap=key.endswith(".ckpt"))

    def module(self, key, *, imports=None, edits=()):
        """Load only pinned upstream bytes, without putting third-party trees on sys.path.

        Resolve selected imports in this module's own namespace. Upstream checkouts
        reuse top-level names such as model, network and block for different classes.
        """
        import builtins

        spec = self.files[key]
        file = self.root / key
        if not file.is_file():
            self.validate(key, file)
        if file.stat().st_size != spec["bytes"]:
            raise ValueError(f"Unexpected source size for {file}")
        source = file.read_bytes()
        if not key.endswith(".py") or hashlib.sha256(source).hexdigest() != spec["sha256"]:
            raise ValueError(f"Unrecognized source file {file}")
        code = source.decode("utf-8")
        for old, new in edits:
            if old not in code:
                raise ValueError(f"Unexpected code in {file}")
            code = code.replace(old, new)

        def resolve(name, globals=None, locals=None, fromlist=(), level=0):
            if imports and name in imports:
                return imports[name]
            return builtins.__import__(name, globals, locals, fromlist, level)

        module = ModuleType(f"_wmzoo_{self.name}_{file.stem}")
        module.__file__ = str(file)
        module.__builtins__ = dict(vars(builtins), __import__=resolve)
        exec(compile(code, str(file), "exec", dont_inherit=True), vars(module))
        return module
