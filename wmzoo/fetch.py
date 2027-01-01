"""Preview or explicitly download third-party files for selected WMZoo models."""

import argparse
import os
from pathlib import Path
import tempfile
from urllib.error import URLError
from urllib.request import urlopen

from ._resources import METHODS, Resources


def _fetch(resources, key):
    spec = resources.files[key]
    path = resources.root / key
    if path.exists():
        resources.validate(key, path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        with urlopen(spec["url"], timeout=120) as response, tmp.open("wb") as out:
            if not response.geturl().startswith("https://"):
                raise ValueError("Expected HTTPS")
            while block := response.read(1 << 20):
                if out.tell() + len(block) > spec["bytes"]:
                    raise ValueError(f"Oversized response for {key}")
                out.write(block)
        resources.validate(key, tmp, downloaded=True)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=METHODS)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--download", action="store_true",
                        help="Retrieve the listed code, configs and weights. Review upstream terms first.")
    args = parser.parse_args(argv)
    seen = set()
    size = 0
    for name in args.models:
        resources = Resources(name, args.cache_dir)
        for key, spec in resources.files.items():
            path = resources.root / key
            if path in seen:
                continue
            seen.add(path)
            size += spec["bytes"]
            print(f"{path} ({spec['bytes']:,} bytes)  {spec['url']}", flush=True)
            if args.download:
                try:
                    _fetch(resources, key)
                except (URLError, OSError, ValueError) as exc:
                    parser.exit(1, f"Could not prepare {path} ({exc}). Check the upstream source "
                                "and retry. For help see docs/weights.md.\n")
    print(f"{len(seen)} files, {size:,} bytes total")
    if not args.download:
        print("Preview only. Add --download to fetch missing files and verify existing ones.")


if __name__ == "__main__":
    main()
