import pickle
import random
from pathlib import Path

import numpy as np
import torch.utils.data.dataset
import torch.nn.functional as F
from monai.transforms import (
    Compose,
    RandFlip,
    RandGaussianNoise,
    RandRotate90,
    RandScaleIntensity,
    RandSpatialCrop,
    Resize,
)
from monai.utils import convert_to_tensor
from utils import register_plugin, get_plugin


@register_plugin('transform', 'betaaug2D')
def betaaug(cfg):
    """
    A data augmentation function that crops, resizes and flips a 2D image randomly.

    Args:
        cfg (dict): A dictionary containing configuration parameters for the data augmentation.

    Returns:
        A Compose object that applies the following transformations to a 2D volume:
        - Randomly crops a region of interest (ROI) from the volume.
        - Resizes the cropped ROI to a specified volume size using bilinear interpolation.
        - Randomly flips the volume along any axis with a probability of 0.5.
    """
    # Extract the minimum size and volume size from the configuration dictionary.
    min_size = int(cfg["vol_size"] * 0.5)
    volume_size = cfg["vol_size"]
    
    # Define a Compose object that applies the following transformations to a 3D volume.
    compose = Compose(
        [RandSpatialCrop(roi_size=(min_size, min_size,)),
         Resize((volume_size, volume_size,), mode="bilinear",
                align_corners=False),
         RandFlip(prob=.5), ])
    
    # Return the Compose object.
    return compose


@register_plugin("dataset", "BetaSegDataset2D")
class BetaSegDataset2D(torch.utils.data.dataset.Dataset):
    """
    A dataset class that samples 2D slices from 3D volumes and applies data augmentation.

    Args:
        cfg (dict): A dictionary containing configuration parameters for the dataset.

    Attributes:
        path_list (list): A list of paths to the input data files.
        pad (int): The amount of padding to add to the input data.
        aug (str): A string indicates data augmentation to the input data.
        vol_size (int): The size of the 2D slices to sample from the 3D volumes.
        key_name_dict (dict): A dictionary mapping file paths to the names of the tensors in the data files.
        data_list (list): A list of tensors representing the input data.

    Methods:
        __len__(): Returns the number of samples in the dataset.
        __getitem__(idx): Returns a randomly sampled 2D slice from the input data at the given index.
        sample_cord(data_idx, axis): Samples a 2D slice from the input data at the given index and axis.

    """

    def __init__(self, cfg):
        self.path_list = cfg["path_list"]
        self.pad = cfg["pad"] 
        self.aug = get_plugin("transform", cfg["aug"])(cfg)
        self.vol_size = (
            cfg["vol_size"] + int(cfg["vol_size"] // cfg["patch_size"])
            if cfg["patch_size"] % 2 == 0
            else cfg["vol_size"]
        ) 
        self.key_name_dict = {
            x: x.split("/")[-1].split("_tensor")[0] for x in self.path_list
        }
        self.data_list = [
            F.pad(torch.load(x)[self.key_name_dict[x]], [self.pad for _ in range(6)])
            for x in self.path_list
        ]

    def __len__(self):
        """
        Returns the number of samples in each epoch.
        """
        return 20000

    def __getitem__(self, idx):
        """
        Returns a randomly sampled 2D slice from the input data at the given index.
        Returns:
            A tensor representing a randomly sampled 2D slice from the input data.
        """
        curr_data_idx = random.randrange(0, len(self.data_list)) # select dataset
        axis = random.randrange(0, 3) # select axis
        return self.sample_cord(curr_data_idx, axis) # return 2D slice

    def sample_cord(self, data_idx, axis):
        """
        Samples a 2D slice from the input data at the given index and axis.

        Args:
            data_idx (int): The index of the input data to sample from.
            axis (int): The axis along which to sample the 2D slice.

        Returns:
            A tensor representing a 2D slice sampled from the input data at the given index and axis.
        """
        data = self.data_list[data_idx] # get dataset
        _, d_z, d_x, d_y = data.shape
        if axis < 1:
            # z axis
            x_sample = torch.randint(
                low=0, high=int(d_x - self.vol_size - 1), size=(1,)
            )
            y_sample = torch.randint(
                low=0, high=int(d_y - self.vol_size - 1), size=(1,)
            )
            z_sample = torch.randint(low=0, high=int(d_z), size=(1,))
            sample = data[0][
                z_sample,
                x_sample : x_sample + self.vol_size,
                y_sample : y_sample + self.vol_size,
            ].unsqueeze(0)
            sample = sample.squeeze(0)
        elif axis < 2:
            # x axis
            x_sample = torch.randint(low=0, high=int(d_x), size=(1,))
            y_sample = torch.randint(
                low=0, high=int(d_y - self.vol_size - 1), size=(1,)
            )
            z_sample = torch.randint(
                low=0, high=int(d_z - self.vol_size - 1), size=(1,)
            )
            sample = data[0][
                z_sample : z_sample + self.vol_size,
                x_sample,
                y_sample : y_sample + self.vol_size,
            ].unsqueeze(0)
            sample = sample.squeeze(0).permute((1, 0, 2))
        else:
            # y axis
            x_sample = torch.randint(
                low=0, high=int(d_x - self.vol_size - 1), size=(1,)
            )
            y_sample = torch.randint(low=0, high=int(d_y), size=(1,))
            z_sample = torch.randint(
                low=0, high=int(d_z - self.vol_size - 1), size=(1,)
            )
            sample = data[0][
                z_sample : z_sample + self.vol_size,
                x_sample : x_sample + self.vol_size,
                y_sample,
            ].unsqueeze(0)
            sample = sample.squeeze(0).permute((2, 0, 1))

        return self.aug(sample)

# ---------------------------------------------------------------------------
# HeiPorSPECTRAL (https://spectralverse-heidelberg.org/HeiPorSPECTRAL/)
#
#   <root>/data/subjects/PXXX/<timestamp>/<timestamp>_SpecCube.dat   raw cube
#   <root>/intermediates/preprocessing/L1/PXXX#<timestamp>.blosc     L1-normalised float16 cube
#
# Every cube is (height, width, channels) = (480, 640, 100), 500-1000 nm.
# ---------------------------------------------------------------------------


class _BloscHeaderUnpickler(pickle.Unpickler):
    """The .blosc header is a pickled (shape, dtype) tuple; allow nothing but numpy dtypes."""

    def find_class(self, module, name):
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        raise pickle.UnpicklingError(f"unexpected global {module}.{name} in blosc header")


def read_blosc_array(path):
    """Reads a single-array .blosc file as written by htc's `compress_file`."""
    import blosc

    with open(path, "rb") as f:
        meta = _BloscHeaderUnpickler(f).load()
        if not isinstance(meta, tuple):
            raise ValueError(f"{path} holds a dict of arrays, expected a single array")
        shape, dtype = meta
        data = blosc.decompress(f.read())
    return np.frombuffer(data, dtype=dtype).reshape(shape)


def read_spec_cube(path):
    """
    Reads a Tivita `*_SpecCube.dat` file as a (480, 640, 100) array.

    The file starts with three big-endian int32 values (the stored shape, (640, 480, 100)),
    followed by big-endian float32 reflectance values. Same layout handling as htc's `read_tivita_hsi`.
    """
    shape = np.fromfile(path, dtype=">i4", count=3)
    cube = np.fromfile(path, dtype=">f4", offset=12).reshape(*shape)
    cube = np.flip(cube, axis=1)  # match RGB image coordinates
    return np.swapaxes(cube, 0, 1)  # (height, width, channels)


@register_plugin("transform", "hsiSpatialAug")
def hsi_spatial_aug(cfg):
    """
    Spatial augmentation for a (channels, height, width) cube crop: random flips along both
    image axes and random 90 degree rotations. The spectra themselves are left untouched.

    cfg keys (all optional): spatial_prob (default 0.5).
    """
    prob = cfg.get("spatial_prob", 0.5)
    return Compose(
        [
            RandFlip(prob=prob, spatial_axis=0),
            RandFlip(prob=prob, spatial_axis=1),
            RandRotate90(prob=prob, spatial_axes=(0, 1)),
        ]
    )


@register_plugin("transform", "hsiSpectralAug")
def hsi_spectral_aug(cfg):
    """
    Spectral augmentation for a (channels, height, width) cube crop. Pixel positions are left untouched.
    - Global intensity scaling (illumination change), factor in [1 - s, 1 + s].
    - Per-band gain jitter, independent factor per spectral channel.
    - Additive Gaussian noise.

    cfg keys (all optional): spectral_prob (default 0.5), spectral_scale (default 0.1),
    spectral_band_scale (default 0.05), spectral_noise_std (default 0.02, in units of the scaled data).
    """
    prob = cfg.get("spectral_prob", 0.5)
    return Compose(
        [
            RandScaleIntensity(factors=cfg.get("spectral_scale", 0.1), prob=prob),
            RandScaleIntensity(factors=cfg.get("spectral_band_scale", 0.05), prob=prob, channel_wise=True),
            RandGaussianNoise(prob=prob, mean=0.0, std=cfg.get("spectral_noise_std", 0.02)),
        ]
    )


@register_plugin("dataset", "HeiPorSpectralDataset")
class HeiPorSpectralDataset(torch.utils.data.dataset.Dataset):
    """
    Random square crops from the HeiPorSPECTRAL hyperspectral cubes, for MAE pretraining.

    Cubes are read lazily (the full dataset is 5756 cubes of ~60 MB each), one crop per
    image per epoch.

    Args:
        cfg (dict):
            root (str): Path to the HeiPorSPECTRAL folder (the one containing `data/` and `intermediates/`).
            source (str): "L1" for the preprocessed blosc cubes (default) or "raw" for the SpecCube.dat files.
            subjects (list[str], optional): Restrict to these subjects, e.g. ["P086", "P087"]. Default: all.
            vol_size (int): Side length of the returned crop.
            crop_size (int, optional): Side length cut from the cube before resizing to `vol_size`.
                Default: `vol_size` (no resizing).
            l1_normalize (bool): L1-normalise each pixel spectrum of raw cubes (default True; the
                L1 source is already normalised).
            scale (float): Multiplier applied to the values (default 1.0). L1-normalised spectra
                sum to 1 over the 100 channels, so 100 gives values with mean 1.
            spatial_aug (str, optional): Name of a registered spatial transform (e.g. "hsiSpatialAug"),
                or None to disable.
            spectral_aug (str, optional): Name of a registered spectral transform (e.g. "hsiSpectralAug"),
                or None to disable. The two are independent of each other.

    Returns per item: float32 tensor of shape (100, vol_size, vol_size).
    """

    def __init__(self, cfg):
        self.root = Path(cfg["root"])
        self.source = cfg.get("source", "L1")
        self.vol_size = cfg["vol_size"]
        self.crop_size = cfg.get("crop_size") or self.vol_size
        self.l1_normalize = cfg.get("l1_normalize", True)
        self.scale = cfg.get("scale", 1.0)
        self.spatial_aug = get_plugin("transform", cfg["spatial_aug"])(cfg) if cfg.get("spatial_aug") else None
        self.spectral_aug = get_plugin("transform", cfg["spectral_aug"])(cfg) if cfg.get("spectral_aug") else None

        if self.source == "L1":
            # PXXX#YYYY_MM_DD_HH_MM_SS.blosc; the folder also holds the colorchecker recordings of
            # the technical validation (0202-00118#*.blosc), which are not animal data
            paths = (self.root / "intermediates" / "preprocessing" / "L1").glob("P*#*.blosc")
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

        # Crop before converting so that only the crop is copied to float32
        height, width, _ = cube.shape
        size = self.crop_size
        top = torch.randint(0, height - size + 1, (1,)).item()
        left = torch.randint(0, width - size + 1, (1,)).item()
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
