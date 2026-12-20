"""Run a project module by its former script name without loading CUDA for discovery."""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def scripts():
    paths = sorted((ROOT / "rvr").glob("*/*.py"))
    paths.extend(ROOT / name for name in ("infer.py", "live_view.py", "fetch.py"))
    index = {}
    for path in paths:
        if path.name.startswith("_") or "__main__" not in path.read_text(encoding="utf-8-sig"):
            continue
        if path.stem in index:
            raise ValueError(f"Duplicate module name {path.stem}")
        index[path.stem] = ".".join(path.relative_to(ROOT).with_suffix("").parts)
    return index


def main():
    index = scripts()
    if len(sys.argv) == 1 or sys.argv[1] in ("--list", "-h", "--help"):
        print("Usage: python run.py NAME [args ...]  |  python run.py --list")
        print("Example: python run.py v15 --help")
        for group in sorted({v.rpartition(".")[0] for v in index.values()}):
            names = sorted(k for k, v in index.items() if v.rpartition(".")[0] == group)
            print(f"\n[{group or 'root'}]\n" + "  ".join(names))
        return
    key = sys.argv.pop(1).removesuffix(".py")
    if key not in index:
        raise SystemExit(f"Unknown command {key!r}. Run python run.py --list")
    runpy.run_module(index[key], run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
