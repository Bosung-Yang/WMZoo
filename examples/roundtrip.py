"""Round-trip a test pattern or a local RGB image through several methods."""

import argparse
from pathlib import Path

import numpy as np

import wmzoo


def load_image(path):
    if path:
        from PIL import Image

        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
    else:
        rng = np.random.default_rng(4)
        y, x = np.mgrid[:256, :256] / 256
        waves = np.stack([
            np.sin(6 * (rng.random() * 3 * x + rng.random() * 2 * y) + rng.random() * 6)
            for _ in range(3)
        ], axis=-1)
        rgb = np.clip(120 + 100 * waves + rng.normal(0, 8, waves.shape), 0, 255).astype(np.uint8)

    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=wmzoo.list_models("posthoc"))
    parser.add_argument("--image", type=Path)
    parser.add_argument("--save-dir", type=Path, help="Write marked PNGs and matching .npy payloads")
    args = parser.parse_args()

    rgb = load_image(args.image)
    for name in args.models:
        model = wmzoo.load(name)
        msg = model.random_message(seed=1)
        marked = model.embed(rgb, msg)
        result = model.detect(marked)
        metric = f"score {result.score:.4f}" if msg is None else f"bit accuracy {result.bit_accuracy(msg):.1%}"
        print(f"{name:20} {model.nbits:4} bits   {metric}")
        if args.save_dir:
            from PIL import Image

            args.save_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(marked).save(args.save_dir / f"{name}.png")
            if msg is not None:
                np.save(args.save_dir / f"{name}.npy", msg)


if __name__ == "__main__":
    main()
