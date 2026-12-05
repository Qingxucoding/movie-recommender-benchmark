"""Download and verify the pinned MovieLens 100K files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", required=True,
                        help="Download two pinned MovieLens 100K files and verify SHA-256")
    parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    metadata = json.loads((root / "configs/dataset_sources.json").read_text(encoding="utf-8"))
    for resource in metadata["dataset_sources"]:
        target = root / resource["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = target.read_bytes() if target.exists() else None
        if payload is None:
            request = urllib.request.Request(resource["url"], headers={"User-Agent": "MovieLensBenchmark/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read()
        if hashlib.sha256(payload).hexdigest() != resource["sha256"]:
            raise ValueError(f"Dataset hash mismatch: {target.name}")
        if not target.exists():
            with target.open("xb") as handle:
                handle.write(payload)
        print(f"Verified: {resource['file']}")


if __name__ == "__main__":
    main()
