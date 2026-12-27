from __future__ import annotations

from pathlib import Path
import sys


def _ensure_src_on_path() -> None:
    src_dir = Path(__file__).resolve().parent / "src"
    src_str = str(src_dir)
    if src_dir.is_dir() and src_str not in sys.path:
        sys.path.insert(0, src_str)


def main() -> int:
    _ensure_src_on_path()
    from szalvetatar.__main__ import main as package_main

    return package_main()


if __name__ == "__main__":
    sys.exit(main())
