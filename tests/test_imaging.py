import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from src.imaging import describe, discover, read_pair, prepare, SPLITS, LABELS, whole_volume


class PairTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.affine = np.diag([-1., -1., 4., 1.])
        self.ct = np.full((48, 48, 3), 30, dtype="int16")
        self.mask = np.zeros_like(self.ct)
        self.mask[21:27, 21:27, 0] = 1
        self.ct[self.mask > 0] = 65
        for split in SPLITS:
            for label in LABELS:
                folder = self.root / split / label
                folder.mkdir(parents=True)
                self.scan = folder / "001_ncct.nii.gz"
                self.roi = folder / "001_ncct-roi.nii.gz"
                self.save(self.ct, self.scan)
                self.save(self.mask, self.roi)

    def save(self, data, path):
        img = nib.Nifti1Image(data, self.affine)
        img.header.set_xyzt_units("mm")
        nib.save(img, path)

    def test_volume_and_padding(self):
        features, x = describe(*read_pair(self.scan, self.roi))
        self.assertAlmostEqual(np.expm1(features["log_ml"]), 36 * 4 / 1000)
        self.assertAlmostEqual(features["contrast"], 35)
        self.assertEqual(x.shape, (4, 64, 64))
        np.testing.assert_array_equal(x[0], x[1])  # first slice is repeated
        self.assertEqual(set(np.unique(x[3])), {0, 1})

    def test_all_slices_and_boundary_lesions(self):
        image = np.full((101, 103, 31), 50, "f")
        mask = np.zeros_like(image, dtype=bool)
        mask[0, 0, 0] = mask[-1, -1, -1] = True
        image[mask] = 120
        image[:, :, 14] = 120
        volume = whole_volume(image, mask)
        self.assertEqual(volume.shape, (2, 24, 48, 48))
        self.assertEqual(volume[1].sum(), 2)
        for i in (0, -1):
            self.assertTrue((volume[:, i, i, i] > 0).all())
        self.assertGreater(volume[0, :, 20, 20].max(), 0)

    def test_single_slice_padded_once(self):
        ct, mask = whole_volume(self.ct[:, :, :1], self.mask[:, :, :1])
        self.assertEqual(mask.sum(), 36)
        self.assertEqual(mask[12].sum(), 36)
        self.assertTrue((ct[:12] == -1).all())

    def test_repeated_ids_are_local_but_duplicate_content_fails(self):
        self.assertEqual(len(discover(self.root)), 4)
        with self.assertRaisesRegex(ValueError, "完全相同"):
            prepare(self.root, self.root / "cache")

    def test_unpaired(self):
        self.roi.unlink()
        with self.assertRaises(ValueError):
            discover(self.root)

    def test_empty_roi(self):
        self.save(self.mask * 0, self.roi)
        with self.assertRaises(ValueError):
            read_pair(self.scan, self.roi)

    def test_affine_mismatch(self):
        self.affine[0, 3] = 1
        self.save(self.mask, self.roi)
        with self.assertRaises(ValueError):
            read_pair(self.scan, self.roi)
