"""Embed once. Compare clean detection with a distortion chain or independent trials."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import wmzoo
from roundtrip import load_image


def parse_step(value):
    if value in wmzoo.list_attacks():
        return {"name": value}
    try:
        step = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a distortion name or a JSON object") from exc
    if not isinstance(step, dict) or step.get("name") not in wmzoo.list_attacks():
        raise argparse.ArgumentTypeError("Unknown distortion. See wmzoo.list_attacks()")
    return step


def describe(step):
    args = ", ".join(f"{k}={v}" for k, v in step.items() if k not in ("original", "name"))
    return step["name"] + (f"({args})" if args else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=wmzoo.list_models("posthoc"))
    parser.add_argument("--image", type=Path, help="Defaults to a deterministic synthetic image")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-dir", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preset", choices=wmzoo.list_presets(), help="Run cases independently (default quick)")
    group.add_argument("--attack", action="append", type=parse_step, help="Repeat to compose steps in order")
    args = parser.parse_args()
    rgb = load_image(args.image)
    if args.attack:
        for step in args.attack:
            if step["name"] == "dropout":
                step["original"] = rgb
        trials = [[{"name": "identity"}], args.attack]
    else:
        trials = [[case] for case in wmzoo.attack_preset(args.preset or "quick", original=rgb)]

    model = wmzoo.load(args.model)
    msg = model.random_message(args.seed)
    marked = model.embed(rgb, msg)
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        if msg is not None:
            np.save(args.save_dir / f"{args.model}.npy", msg)

    print(f"{model.name}   {model.nbits} bits   seed={args.seed}")
    metric = "score" if msg is None else "bit accuracy"
    print(f"trial     size    {metric:>12}    distortion")
    for i, chain in enumerate(trials):
        label = " > ".join(map(describe, chain))
        received = wmzoo.attack(marked, chain, seed=args.seed)
        h, w = received.shape[:2]
        if args.save_dir:
            Image.fromarray(received).save(args.save_dir / f"{args.model}-{i:03}.png")
        try:
            result = model.detect(received)
            score = f"{result.score:.4f}" if msg is None else f"{result.bit_accuracy(msg):.2%}"
        except ValueError as exc:
            if model.name not in ("dwtdct", "dwtdctsvd", "rivagan") or h*w >= 65536:
                raise
            score = "unreadable"
            label += f" ({exc})"
        print(f"{i:03}  {w:4}x{h:<4}  {score:>12}    {label}")


if __name__ == "__main__":
    main()
