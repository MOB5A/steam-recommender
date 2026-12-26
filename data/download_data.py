"""Download the Steam dataset files from Google Drive into ``data/``.

Usage:
    python data/download_data.py            # download missing files
    python data/download_data.py --force    # re-download everything
    python data/download_data.py --check    # only verify checksums

Requires ``gdown`` (``pip install gdown``).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent

FILES = {
    "games.parquet": {
        "id": "1IhU-7Xzf4N53LvWD080y7nhdw1iR-WOa",
        "md5": "390b57330e6dd829ba3f97acaa32219c",
        "size": 113_121_404,
    },
    "games_clean_featured.parquet": {
        "id": "16a-T58IzqtzEBYXUrc1AnrLfB1XzOSJF",
        "md5": "93b890731473757f6a459d4efad96130",
        "size": 222_934_447,
    },
}


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid(path: Path, expected_md5: str) -> bool:
    return path.exists() and md5sum(path) == expected_md5


def download(name: str, spec: dict, force: bool) -> bool:
    target = DATA_DIR / name
    if not force and is_valid(target, spec["md5"]):
        print(f"[ok] {name} already present and verified")
        return True
    try:
        import gdown
    except ImportError:
        print("gdown is not installed. Run: pip install gdown", file=sys.stderr)
        return False
    print(f"[..] downloading {name} ({spec['size'] / 1024 / 1024:.0f} MB)")
    gdown.download(id=spec["id"], output=str(target), quiet=False, resume=True)
    if is_valid(target, spec["md5"]):
        print(f"[ok] {name} downloaded and verified")
        return True
    print(f"[!!] {name} checksum mismatch; delete it and retry", file=sys.stderr)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download files even if they are valid")
    parser.add_argument("--check", action="store_true", help="only verify checksums of existing files")
    args = parser.parse_args()

    ok = True
    for name, spec in FILES.items():
        target = DATA_DIR / name
        if args.check:
            valid = is_valid(target, spec["md5"])
            print(f"[{'ok' if valid else '!!'}] {name}: {'verified' if valid else 'missing or checksum mismatch'}")
            ok = ok and valid
        else:
            ok = download(name, spec, args.force) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
