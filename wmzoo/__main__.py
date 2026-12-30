"""Print the model catalog, without downloading anything."""

from . import list_models, model_info


def main():
    print(f"{'ID':20} {'TYPE':12} {'BITS':>4}  {'BACKEND':21} EXTRAS")
    for name in list_models():
        m = model_info(name)
        print(f"{name:20} {m.kind:12} {m.nbits:4}  {m.backend:21} [{m.extra}]")


if __name__ == "__main__":
    main()
