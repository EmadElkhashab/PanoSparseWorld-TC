"""CPU tests for the retrying disk reads. Run from the repo root: pytest -q tests/test_robust_io.py"""
import pytest
from mmcv.fileio.file_client import HardDiskBackend

import loaders.robust_io as robust_io


def test_a_read_waits_for_a_file_that_comes_back(tmp_path, monkeypatch):
    path = tmp_path / 'img.jpg'
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        path.write_bytes(b'jpeg')            # the file reappears during the first wait

    monkeypatch.setattr(robust_io.time, 'sleep', sleep)
    assert HardDiskBackend().get(str(path)) == b'jpeg'
    assert waits == [2.0]


def test_a_file_that_stays_missing_still_raises(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(robust_io.time, 'sleep', waits.append)
    with pytest.raises(FileNotFoundError):
        HardDiskBackend().get(str(tmp_path / 'missing.jpg'))
    assert waits == [2.0, 4.0, 8.0, 16.0, 32.0]
