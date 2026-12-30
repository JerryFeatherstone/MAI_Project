"""Full-field and physical lesion views. The cache holds no model weights."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from . import imaging

SIDE = 256
FULL, LOCAL = 24, 16
SHAPE = (2, FULL + LOCAL, SIDE, SIDE)


def lesion_volume(ct, roi, spacing):
    """Fit all foreground voxel centres with at least 4 mm margin on each side."""
    bounds = ndi.find_objects(roi, max_label=1)[0]
    center = np.array([(b.start + b.stop - 1) / 2 for b in bounds])
    extent = np.array([b.stop - b.start for b in bounds]) * spacing
    side = max(128., max(extent[:2]) + 8.)
    depth = max(80., extent[2] + 8.)
    size = np.array([SIDE, SIDE, LOCAL])
    step = np.array([side, side, depth]) / size / spacing
    origin = center - step * (size - 1) / 2
    if ct.shape[2] == 1:
        origin[2] = -(LOCAL // 2) * step[2]
    # Resample straight from the source, never from the pooled whole-head view.
    def sample(a, order, fill):
        return ndi.affine_transform(a, np.diag(step), offset=origin, output_shape=tuple(size),
                                    order=order, output=np.float32, cval=fill, prefilter=False)

    image = sample(ct, 1, -20)
    mask = sample(roi, 0, 0)
    # Nearest-neighbour sampling can miss isolated voxels. Also project every
    # original positive centre to its nearest output cell.
    xyz = np.argwhere(roi[bounds]) + [b.start for b in bounds]
    ijk = np.rint((xyz - origin) / step).astype(int)
    if np.any(ijk < 0) or np.any(ijk >= size):
        raise ValueError("局部视野未覆盖整个 ROI")
    mask[tuple(ijk.T)] = 1
    return np.stack([image, mask]).transpose(0, 3, 1, 2)


def encode(ct, roi, spacing):
    head = imaging.whole_volume(ct, roi, (FULL, SIDE, SIDE))
    local = lesion_volume(ct, roi, spacing)
    packed = np.empty(SHAPE, dtype=np.uint8)
    packed[0, :FULL] = np.rint((head[0] + 1) * 70)
    packed[0, FULL:] = np.rint(np.clip(local[0], -20, 120) + 20)
    packed[1, :FULL] = head[1]
    packed[1, FULL:] = local[1]
    if not packed[1, :FULL].any() or not packed[1, FULL:].any():
        raise ValueError("高分辨率输入的 ROI 为空")
    return packed


def prepare_highres(root="data", cache="cache", workers=3):
    """Same deterministic exam order as imaging.prepare. Map file by batch."""
    pairs = imaging.discover(root)
    key = hashlib.sha256(Path(__file__).read_bytes() + Path(imaging.__file__).read_bytes())
    for _, _, p, m in pairs:
        for path in (p, m):
            st = path.stat()
            key.update(str((path.as_posix(), st.st_size, st.st_mtime_ns)).encode())
    target = Path(cache) / ("highres-" + key.hexdigest() + ".npy")
    shape = (len(pairs), *SHAPE)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part.npy")
        output = np.lib.format.open_memmap(tmp, mode="w+", dtype="uint8", shape=shape)

        def store_one(i):
            output[i] = encode(*imaging.read_pair(*pairs[i][2:]))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(store_one, range(len(pairs))))
        output.flush()
        del output
        tmp.replace(target)
    array = np.load(target, mmap_mode="c", allow_pickle=False)
    if array.shape != shape or array.dtype != np.uint8:
        raise ValueError("高分辨率缓存与数据不一致")
    return array
