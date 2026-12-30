"""Cache 512 x 512 full-field inputs in tile order, separate from local views."""
import hashlib
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from . import imaging
from .highres import FULL

PLANE = 512
PATCH = 8


def full_tiles(ct, mask):
    """Keep native 512 planes, and resample smaller source planes to 512."""
    image, roi = imaging.whole_volume(ct, mask, (FULL, PLANE, PLANE))
    if not roi.any():
        raise ValueError("512 全局输入缺失病灶")
    packed = np.stack([np.rint(70 * image), 70 * roi], axis=1).astype(np.int8)
    cells = PLANE // PATCH
    return packed.reshape(FULL, 2, cells, PATCH, cells, PATCH).transpose(0, 2, 4, 1, 3, 5)


def prepare_full(root="data", cache="cache", workers=2):
    pairs = imaging.discover(root)
    key = hashlib.sha256(Path(__file__).read_bytes() + Path(imaging.__file__).read_bytes())
    shape = (len(pairs), FULL, PLANE//PATCH, PLANE//PATCH, 2, PATCH, PATCH)
    key.update(str(shape).encode())
    for _, _, p, m in pairs:
        for path in (p, m):
            st = path.stat()
            key.update(str((path.as_posix(), st.st_size, st.st_mtime_ns)).encode())
    target = Path(cache) / ("full512-" + key.hexdigest() + ".npy")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(f".{os.getpid()}.part.npy")
        output = np.lib.format.open_memmap(tmp, mode="w+", dtype="int8", shape=shape)

        def store_one(i):
            ct, mask, _ = imaging.read_pair(*pairs[i][2:])
            output[i] = full_tiles(ct, mask)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(store_one, range(len(pairs))))
        output.flush()
        del output
        tmp.replace(target)
    result = np.load(target, mmap_mode="c", allow_pickle=False)
    if result.shape != shape or result.dtype != np.int8:
        raise ValueError("512 缓存与数据不一致")
    return result
