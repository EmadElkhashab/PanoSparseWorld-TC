"""Disk reads that retry. The dataset sits on NFS (data/nuscenes/samples links to
/home/datasets), where a file can vanish for a moment: a FileNotFoundError in one data-loader
worker killed a 27 h training run on 16 Oct. mmcv.imread and every other mmcv file read go
through HardDiskBackend.get, so wrapping it covers mmdet3d's loaders and ours."""
import functools
import time

from mmcv.fileio.file_client import HardDiskBackend

ATTEMPTS, FIRST_WAIT = 6, 2.0  # waits of 2, 4, 8, 16 and 32 s: about a minute in all


def with_retries(read):
    @functools.wraps(read)
    def wrapped(self, filepath):
        for n in range(ATTEMPTS):
            try:
                return read(self, filepath)
            except OSError:
                if n == ATTEMPTS - 1:
                    raise
                time.sleep(FIRST_WAIT * 2 ** n)
    wrapped.retries = True
    return wrapped


if not getattr(HardDiskBackend.get, 'retries', False):
    HardDiskBackend.get = with_retries(HardDiskBackend.get)
