#!/usr/bin/env python3
"""Download and extract MVTec AD.

The images are not stored in this repository. This script pulls the public
archive from a Hugging Face mirror of the official MVTec release and checks
the sha256. The dataset itself is CC BY-NC-SA 4.0; see
https://www.mvtec.com/company/research/datasets/mvtec-ad
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = (
    "https://huggingface.co/datasets/micguida1/mvtech_anomaly_detection/"
    "resolve/main/mvtec_anomaly_detection.tar.xz"
)
EXPECTED_SIZE = 5_264_982_680
# sha256 of mvtec_anomaly_detection.tar.xz from the Hugging Face mirror.
EXPECTED_SHA256 = "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == EXPECTED_SIZE:
        print(f"already present: {dest}")
        return
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, tmp.open("wb") as handle:
        total = int(response.headers.get("Content-Length", "0") or 0)
        read = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            read += len(chunk)
            if total:
                print(f"\r  {read / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
        print()
    if tmp.stat().st_size != EXPECTED_SIZE:
        raise RuntimeError(f"size {tmp.stat().st_size} != expected {EXPECTED_SIZE}")
    tmp.replace(dest)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract(archive: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    print(f"extracting into {output}")
    with tarfile.open(archive, "r:xz") as tar:
        tar.extractall(path=output, filter="data")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MVTec AD")
    parser.add_argument("--output", default="data", help="Directory to extract categories into")
    parser.add_argument("--archive", default="data/mvtec_anomaly_detection.tar.xz")
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()
    archive = Path(args.archive)
    output = Path(args.output)
    _download(URL, archive)
    if EXPECTED_SHA256:
        digest = _sha256(archive)
        if digest != EXPECTED_SHA256:
            raise SystemExit(f"sha256 mismatch: {digest}")
        print(f"sha256 ok {digest}")
    if args.skip_extract:
        return
    marker = output / "bottle" / "train" / "good"
    if marker.is_dir():
        print(f"categories already extracted under {output}")
        return
    _extract(archive, output)
    if not marker.is_dir():
        raise SystemExit(f"extraction finished but {marker} is missing")
    print("done")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(1)
