"""Read original camera JPEGs from loose files or a run's lossless JPEG XL archive.

Restore loose files for external tools with
    python -m autotune.robot.recording.frames RUN --restore
Without --restore the command verifies the archive and every reconstructed JPEG.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

ARCHIVE = "frames.jxl.zip"


@lru_cache(maxsize=2)
def _open(path, mtime_ns):
    # Archives are immutable. Include the modification time to notice replacements.
    archive = zipfile.ZipFile(path)
    manifest = json.loads(archive.read("manifest.json"))
    if len(archive.infolist()) != 1 + len(manifest):
        raise ValueError(f"Unexpected entry count in {path}")
    for name in manifest:
        if not re.fullmatch(r"frames/(stand|wrist)/[0-9]+\.jpg", name):
            raise ValueError(f"Unexpected frame name in {path}: {name}")
    return archive, manifest


def _archive(run):
    path = run / ARCHIVE
    return _open(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=16)
def _jpeg(archive, name, size, sha256):
    # Request JPEG reconstruction, never a pixel decode followed by re-encoding.
    try:
        jpeg = subprocess.run(
            ["djxl", "-", "-", "--output_format=jpg", "--quiet", "--num_threads=1"],
            input=archive.read(name + ".jxl"), stdout=subprocess.PIPE, check=True,
        ).stdout
    except FileNotFoundError as exc:
        raise RuntimeError("Archived recordings need djxl (brew install jpeg-xl)") from exc
    if len(jpeg) != size or hashlib.sha256(jpeg).hexdigest() != sha256:
        raise ValueError(f"JPEG checksum mismatch for {name} in {archive.filename}")
    return jpeg


def frame_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        if path.parent.parent.name != "frames":
            raise
        run = path.parent.parent.parent
        if not (run / ARCHIVE).is_file():
            raise
        archive, manifest = _archive(run)
        name = path.relative_to(run).as_posix()
        if name not in manifest:
            raise
        size, _, _, _, digest = manifest[name]
        return _jpeg(archive, name, size, digest)


def read_bgr(path: Path):
    """Like cv2.imread, return None for a missing frame."""
    import cv2
    import numpy as np

    if path.is_file():
        return cv2.imread(str(path))
    try:
        jpeg = frame_bytes(path)
    except FileNotFoundError:
        return None
    return cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)


def frame_paths(run: Path, camera: str):
    folder = run / "frames" / camera
    paths = set(folder.glob("*.jpg"))
    if (run / ARCHIVE).is_file():
        _, manifest = _archive(run)
        paths.update(run / name for name in manifest if name.startswith(f"frames/{camera}/"))
    return sorted(paths)


def verify(run: Path, restore=False):
    """Verify the ZIP and the original JPEG hashes. Never overwrite an existing file."""
    run = run.resolve()
    with (run / ARCHIVE).open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    if checksum != (run / (ARCHIVE + ".sha256")).read_text().split()[0]:
        raise ValueError(f"Archive checksum mismatch in {run}")
    archive, manifest = _archive(run)
    for name, (size, mtime, _, mode, digest) in manifest.items():
        jpeg = _jpeg(archive, name, size, digest)
        if not restore:
            continue
        path = run / name
        if path.resolve() != path:
            raise ValueError(f"Refusing to restore through a symlink: {path}")
        if path.exists():
            if path.read_bytes() != jpeg:
                raise FileExistsError(f"Different image already exists: {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
            temp.write(jpeg)
            temp.flush()
            os.fsync(temp.fileno())
            os.chmod(temp.name, mode & 0o777)
            os.utime(temp.name, ns=(mtime, mtime))
            os.link(temp.name, path)
    return len(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--restore", action="store_true", help="also restore missing JPEGs in place")
    args = parser.parse_args()
    n = verify(args.run, args.restore)
    print(f"{n} original JPEGs verified" + (" and present on disk" if args.restore else ""))
