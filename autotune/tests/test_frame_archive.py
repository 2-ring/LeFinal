import hashlib
import json
import shutil
import subprocess
import zipfile

import cv2
import numpy as np
import pytest

from autotune.robot.recording import frames


@pytest.fixture
def archived(tmp_path):
    if not shutil.which("cjxl") or not shutil.which("djxl"):
        pytest.skip("JPEG XL tools unavailable")
    pixels = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
    jpeg = cv2.imencode(".jpg", pixels)[1].tobytes()
    jxl = subprocess.run(
        ["cjxl", "-", "-", "--lossless_jpeg=1", "--quiet"], input=jpeg,
        stdout=subprocess.PIPE, check=True,
    ).stdout
    name = "frames/stand/123.jpg"
    info = [len(jpeg), 123456789, 1, 0o644, hashlib.sha256(jpeg).hexdigest()]
    path = tmp_path / frames.ARCHIVE
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(name + ".jxl", jxl)
        archive.writestr("manifest.json", json.dumps({name: info}))
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / (frames.ARCHIVE + ".sha256")).write_text(checksum + "  " + frames.ARCHIVE)
    return tmp_path / name, jpeg


def test_restore_and_read_archive(tmp_path, archived):
    path, jpeg = archived
    assert frames.frame_paths(tmp_path, "stand") == [path]
    assert frames.frame_paths(tmp_path, "wrist") == []
    assert frames.frame_bytes(path) == jpeg
    image = frames.read_bgr(path)
    assert frames.verify(tmp_path) == 1
    assert not path.exists()
    assert frames.verify(tmp_path, restore=True) == 1
    assert path.read_bytes() == jpeg
    np.testing.assert_array_equal(image, cv2.imread(str(path)))
    assert frames.frame_paths(tmp_path, "stand") == [path]
    path.write_bytes(b"new file")
    with pytest.raises(FileExistsError):
        frames.verify(tmp_path, restore=True)
    assert frames.frame_bytes(path) == b"new file"


def test_reject_damaged_archive(tmp_path, archived):
    path, _ = archived
    with (tmp_path / frames.ARCHIVE).open("ab") as f:
        f.write(b"unexpected data")
    with pytest.raises(ValueError, match="checksum"):
        frames.verify(tmp_path, restore=True)
    assert not path.exists()


def test_missing_frame(tmp_path):
    path = tmp_path / "frames/wrist/999.jpg"
    assert frames.read_bgr(path) is None
    with pytest.raises(FileNotFoundError):
        frames.frame_bytes(path)
