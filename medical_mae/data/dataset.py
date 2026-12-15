import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monai.utils import convert_to_tensor
from torch.utils.data import Dataset

from medical_mae.data.readers import read_blosc_array, read_spec_cube
from medical_mae.data.split import cube_path, image_name_of
from medical_mae.data.transforms import build_augs


class HeiPorSpectralDataset(Dataset):
    """
    Random square crops from the HeiPorSPECTRAL hyperspectral cubes, for MAE pretraining.

    Cubes are read lazily (the full dataset is 5756 cubes of ~60 MB each), one crop per
    image per epoch.

    Args:
        cfg (dict):
            root (str): Path to the HeiPorSPECTRAL folder (the one containing `data/` and `intermediates/`).
            l1_dir (str, optional): Folder with the L1 .blosc cubes, e.g. a copy on local disk
                (scripts/cache_l1.sh). Default: <root>/intermediates/preprocessing/L1.
            source (str): "L1" for the preprocessed blosc cubes (default) or "raw" for the SpecCube.dat files.
            subjects (list[str], optional): Restrict to these subjects, e.g. ["P086", "P087"]. Default: all.
            vol_size (int): Side length of the returned crop.
            crop_size (int, optional): Side length cut from the cube before resizing to `vol_size`.
                Default: `vol_size` (no resizing).
            l1_normalize (bool): L1-normalise each pixel spectrum of raw cubes (default True; the
                L1 source is already normalised).
            scale (float): Multiplier applied to the values (default 1.0). L1-normalised spectra
                sum to 1 over the 100 channels, so 100 gives values with mean 1.
            spatial_aug (bool): Random flips and 90 degree rotations (see `transforms.build_spatial_aug`).
            spectral_aug (bool): Random intensity scaling, per-band gain and noise
                (see `transforms.build_spectral_aug`). The two are independent of each other.
        images (list[str], optional): Use only these image names (e.g. one split of `data/split.py`,
            "P086#2021_04_15_09_22_02"). Default: every image found under `root`.

    Returns per item: float32 tensor of shape (100, vol_size, vol_size).
    """

    def __init__(self, cfg, images=None):
        self.root = Path(cfg["root"])
        self.source = cfg.get("source", "L1")
        self.vol_size = cfg["vol_size"]
        self.crop_size = cfg.get("crop_size") or self.vol_size
        self.l1_normalize = cfg.get("l1_normalize", True)
        self.scale = cfg.get("scale", 1.0)
        self.l1_dir = cfg.get("l1_dir")
        # with gpu_aug the batches are augmented on the GPU instead (transforms.BatchAugment)
        self.spatial_aug, self.spectral_aug = (None, None) if cfg.get("gpu_aug") else build_augs(cfg)

        if images is not None:
            if self.source not in ("L1", "raw"):
                raise ValueError(f"Unknown source {self.source!r}, expected 'L1' or 'raw'")
            images = [(name.split("#")[0], cube_path(self.root, self.source, name, self.l1_dir)) for name in images]
        elif self.source == "L1":
            # PXXX#YYYY_MM_DD_HH_MM_SS.blosc; the folder also holds the colorchecker recordings of
            # the technical validation (0202-00118#*.blosc), which are not animal data
            paths = Path(self.l1_dir or self.root / "intermediates" / "preprocessing" / "L1").glob("P*#*.blosc")
            images = [(p.stem.split("#")[0], p) for p in paths]
        elif self.source == "raw":
            # PXXX/YYYY_MM_DD_HH_MM_SS/YYYY_MM_DD_HH_MM_SS_SpecCube.dat
            paths = (self.root / "data" / "subjects").glob("P*/*/*_SpecCube.dat")
            images = [(p.parent.parent.name, p) for p in paths]
        else:
            raise ValueError(f"Unknown source {self.source!r}, expected 'L1' or 'raw'")

        subjects = cfg.get("subjects")
        if subjects:
            images = [(s, p) for s, p in images if s in set(subjects)]
        self.path_list = sorted(p for _, p in images)
        if not self.path_list:
            raise FileNotFoundError(
                f"No HeiPorSPECTRAL cubes found under {self.root} (source={self.source}, subjects={subjects})"
            )

    def __len__(self):
        return len(self.path_list)

    def _read(self, idx):
        path = self.path_list[idx]
        return read_blosc_array(path) if self.source == "L1" else read_spec_cube(path)

    def _normalize(self, sample):
        if self.source == "raw" and self.l1_normalize:
            sample = torch.nan_to_num(sample / sample.abs().sum(dim=0, keepdim=True))
        if self.scale != 1.0:
            sample = sample * self.scale
        return sample

    def load_cube(self, idx):
        """Full (channels, height, width) cube with the training normalisation but without crop
        or augmentation, e.g. as input for inference."""
        cube = np.ascontiguousarray(self._read(idx), dtype=np.float32)
        return self._normalize(torch.from_numpy(cube).permute(2, 0, 1)).contiguous()

    def __getitem__(self, idx):
        cube = self._read(idx)
        height, width, _ = cube.shape
        size = self.crop_size
        top = torch.randint(0, height - size + 1, (1,)).item()
        left = torch.randint(0, width - size + 1, (1,)).item()
        return self._crop(cube, top, left)

    def _crop(self, cube, top, left):
        # Crop before converting so that only the crop is copied to float32
        size = self.crop_size
        crop = np.ascontiguousarray(cube[top : top + size, left : left + size], dtype=np.float32)
        sample = torch.from_numpy(crop).permute(2, 0, 1)  # (channels, height, width)

        sample = self._normalize(sample)
        if size != self.vol_size:
            sample = F.interpolate(
                sample[None], size=(self.vol_size, self.vol_size), mode="bilinear", align_corners=False
            )[0]
        if self.spatial_aug is not None:
            sample = self.spatial_aug(sample)
        if self.spectral_aug is not None:
            sample = self.spectral_aug(sample)

        return convert_to_tensor(sample, track_meta=False).contiguous()


class FixedCropDataset(HeiPorSpectralDataset):
    """
    Deterministic crops for evaluation: `crops_per_image` crops per image at positions that depend only
    on `seed` and the image name, without augmentation. Item i is a (crops_per_image, 100, vol_size, vol_size)
    tensor for image i.
    """

    def __init__(self, cfg, images, crops_per_image=2, seed=0):
        super().__init__(dict(cfg, spatial_aug=False, spectral_aug=False), images=images)
        self.crops_per_image = crops_per_image
        self.seed = seed

    def __getitem__(self, idx):
        cube = self._read(idx)
        height, width, _ = cube.shape
        size = self.crop_size
        # stable per image (not per index), so that a crop does not move when the image list changes
        name = image_name_of(self.path_list[idx], self.source)
        rng = np.random.default_rng([self.seed, zlib.crc32(name.encode())])
        tops = rng.integers(0, height - size + 1, self.crops_per_image)
        lefts = rng.integers(0, width - size + 1, self.crops_per_image)
        return torch.stack([self._crop(cube, int(t), int(l)) for t, l in zip(tops, lefts)])
