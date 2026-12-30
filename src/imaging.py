"""Read paired exams and build numeric features, local views and whole volumes."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

LABELS = ("PICH", "CVST")
SPLITS = ("Train", "Test")
VOLUME_SHAPE = (24, 48, 48)  # depth, left-right, anterior-posterior


def whole_volume(ct, roi, output_shape=VOLUME_SHAPE):
    """Pool the entire field of view, including both end slices and small ROIs."""
    single = ct.shape[2] == 1
    size = (1, *output_shape[1:]) if single else output_shape
    pooled = np.clip(ct.transpose(2, 0, 1), -20, 120).astype("f")
    mask = roi.transpose(2, 0, 1)
    for axis in (1, 2, 0):
        n, target = pooled.shape[axis], size[axis]
        edges = np.arange(target + 1) * n // target
        starts = edges[:-1]
        if n < target:
            pooled = np.take(pooled, starts, axis=axis)
            mask = np.take(mask, starts, axis=axis)
        else:
            shape = [1, 1, 1]
            shape[axis] = target
            pooled = np.add.reduceat(pooled, starts, axis=axis)
            pooled /= np.diff(edges).reshape(shape)
            mask = np.maximum.reduceat(mask, starts, axis=axis)
    pooled = (pooled - 50) / 70
    if single:
        out = np.zeros((2, *output_shape), dtype="f")
        out[0].fill(-1)
        out[:, output_shape[0] // 2] = np.stack([pooled[0], mask[0]])
        return out
    return np.stack([pooled, mask])


def discover(root):
    pairs = []
    for split in SPLITS:
        for label, name in enumerate(LABELS):
            folder = Path(root) / split / name
            files = set(folder.glob("*.nii.gz"))
            scans = sorted(folder.glob("*_ncct.nii.gz"))
            masks = [p.with_name(p.name[:-7] + "-roi.nii.gz") for p in scans]
            if not scans or files != set(scans + masks):
                raise ValueError(f"{split}/{name} 有缺失、多余或未配对的 NIfTI 文件")
            pairs.extend((split, label, p, m) for p, m in zip(scans, masks))
    return pairs


def read_pair(scan, roi):
    image, mask = nib.load(scan), nib.load(roi)
    if (len(image.shape) != 3 or image.shape != mask.shape or
            not np.allclose(image.affine, mask.affine, atol=1e-3, rtol=0)):
        raise ValueError("影像与 ROI 尺寸或仿射矩阵不匹配")
    if nib.aff2axcodes(image.affine) != ("L", "P", "S") or image.header.get_xyzt_units()[0] != "mm":
        raise ValueError("本实验要求 LPS 轴向排列且长度单位为 mm")
    spacing = np.array(image.header.get_zooms(), float)
    ct, seg = np.asanyarray(image.dataobj), np.asanyarray(mask.dataobj)
    if not all(np.isfinite(x).all() for x in (ct, seg, spacing)) or min(spacing) <= 0:
        raise ValueError("存在非有限值或异常体素间距")
    if seg.min() < 0 or seg.max() <= 0:
        raise ValueError("ROI 为空或存在负标签")
    return ct, seg > 0, spacing


def describe(ct, roi, spacing):
    # Find the tight 3D box, including all disconnected components.
    box = ndi.find_objects(roi, max_label=1)[0]
    xyz = np.argwhere(roi[box]) + [s.start for s in box]
    values = ct[box][roi[box]].astype(float)
    n = len(values)
    extent = np.array(roi[box].shape) * spacing
    eig = np.linalg.eigvalsh(np.cov((xyz * spacing).T, bias=True)) if n > 1 else np.zeros(3)
    eig = np.maximum(eig, 0)
    q10, q25, q50, q75, q90 = np.percentile(values, [10, 25, 50, 75, 90])
    probs = np.histogram(np.clip(values, -20, 140), bins=32, range=(-20, 140))[0] / n
    probs = probs[probs > 0]
    area = roi.sum(axis=(0, 1))
    k = int(area.argmax())
    main = roi[:, :, k]
    center = np.argwhere(main).mean(axis=0)
    # Approximate head-relative position using the largest tissue component.
    regions, count = ndi.label(ct[:, :, k] > -100)
    if count == 0:
        raise ValueError("无法估计头部边界")
    head = np.argmax(np.bincount(regions.ravel())[1:]) + 1
    bounds = ndi.find_objects(regions)[head - 1]
    rel = [(c - a.start) / (a.stop - a.start) for c, a in zip(center, bounds)]
    # In-plane rim on the largest slice, restricted to the soft tissue window.
    distance = ndi.distance_transform_edt(~main, sampling=spacing[:2])
    plane = ct[:, :, k].astype(float)
    rim = plane[(distance > 0) & (distance <= 5) & (plane >= 0) & (plane <= 100)]
    if not len(rim):
        raise ValueError("最大层没有可用的周边组织")
    # Mean first-neighbour absolute difference within the mask, in-plane.
    crop = ct[box].astype(float)
    inside = roi[box]
    total, edges = 0., 0
    for axis in (0, 1):
        mask_axis = np.moveaxis(inside, axis, 0)
        both = np.moveaxis(mask_axis[:-1] & mask_axis[1:], 0, axis)
        total += np.abs(np.diff(crop, axis=axis))[both].sum()
        edges += both.sum()
    features = dict(
        log_ml=np.log1p(n * np.prod(spacing) / 1000),
        z_mm=extent[2], width_mm=max(extent[:2]), height_mm=min(extent[:2]),
        max_cm2=area[k] * np.prod(spacing[:2]) / 100,
        fill=n / roi[box].size, elongation=np.sqrt(eig[1] / max(eig[2], 1e-8)),
        flatness=np.sqrt(eig[0] / max(eig[2], 1e-8)),
        lateral=abs(rel[0] - .5), posterior=rel[1], slice_fraction=(k+.5)/len(area),
        mean=values.mean(), sd=values.std(), p10=q10, median=q50, p90=q90,
        iqr=q75-q25, entropy=-(probs * np.log2(probs)).sum(),
        roughness=total / max(edges, 1), rim_mean=rim.mean(), rim_sd=rim.std(),
        contrast=plane[main].mean() - rim.mean(),
    )
    # 96 mm field of view, 64 pixels. Repeat an edge slice when necessary.
    offsets = (np.arange(64) - 31.5) * 1.5
    grid = np.meshgrid(*(c + offsets/s for c, s in zip(center, spacing[:2])), indexing="ij")
    planes = [ndi.map_coordinates(ct[:, :, j].astype("f"), grid, order=1, cval=-20)
              for j in np.clip([k-1, k, k+1], 0, len(area)-1)]
    window = (np.clip(planes, -20, 120) - 50) / 70
    mask = ndi.map_coordinates(main.astype("f"), grid, order=0)
    return features, np.stack([*window, mask])


def extract(pair):
    _, _, scan, roi = pair
    ct, seg, spacing = read_pair(scan, roi)
    digest = hashlib.sha256(ct.tobytes(order="F")).hexdigest()
    features, view = describe(ct, seg, spacing)
    return features, view, digest, spacing, whole_volume(ct, seg), ct.shape[2]


def prepare(root="data", cache="cache", workers=4):
    pairs = discover(root)
    # A change to this module, a path, size or modification time invalidates the cache.
    key = hashlib.sha256(Path(__file__).read_bytes())
    for split, label, scan, roi in pairs:
        for p in (scan, roi):
            info = p.stat()
            key.update(str((p.as_posix(), info.st_size, info.st_mtime_ns)).encode())
    target = Path(cache) / (key.hexdigest() + ".npz")
    if not target.exists():
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows, views, hashes, spacing, volumes, depths = zip(*pool.map(extract, pairs))
        if len(set(hashes)) != len(pairs):
            raise ValueError("发现体素内容完全相同的影像，需人工检查数据划分")
        target.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(target, X=[list(r.values()) for r in rows], names=list(rows[0]),
                            views=views, spacing=spacing, volumes=volumes, depths=depths,
                            y=[p[1] for p in pairs],
                            split=[p[0] for p in pairs])
    with np.load(target, allow_pickle=False) as saved:
        return dict(saved)
