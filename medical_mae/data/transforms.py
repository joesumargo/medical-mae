"""Augmentations for (channels, height, width) hyperspectral crops. Spatial and spectral ones are independent."""

import torch

from monai.transforms import Compose, RandFlip, RandGaussianNoise, RandRotate90, RandScaleIntensity


def build_spatial_aug(cfg):
    """
    Spatial augmentation for a (channels, height, width) cube crop: random flips along both
    image axes and random 90 degree rotations. The spectra themselves are left untouched.

    cfg keys (optional): spatial_prob (default 0.5).
    """
    prob = cfg.get("spatial_prob", 0.5)
    return Compose(
        [
            RandFlip(prob=prob, spatial_axis=0),
            RandFlip(prob=prob, spatial_axis=1),
            RandRotate90(prob=prob, spatial_axes=(0, 1)),
        ]
    )


def build_spectral_aug(cfg):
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


def build_augs(cfg):
    """(spatial, spectral) augmentation for the DATASET config; each is None if disabled (spatial_aug/spectral_aug)."""
    spatial = build_spatial_aug(cfg) if cfg.get("spatial_aug") else None
    spectral = build_spectral_aug(cfg) if cfg.get("spectral_aug") else None
    return spatial, spectral


class BatchAugment:
    """
    The augmentations of `build_spatial_aug` and `build_spectral_aug` for a whole (batch, channels, height, width)
    batch on the GPU, every crop drawn independently and with the same distributions as the MONAI transforms:

    - spatial (each with probability spatial_prob): flip along height, flip along width, rotation by k * 90 degrees
      with k uniform in {1, 2, 3} (MONAI RandRotate90, max_k=3)
    - spectral (each with probability spectral_prob): global intensity factor 1 + U(-s, s), per-band factor
      1 + U(-b, b), additive Gaussian noise N(0, sigma) with sigma ~ U(0, noise_std) (MONAI's sample_std=True)

    On the CPU the spectral part (2.56 M noise values per 160 px crop) is ~85% of a loader worker's time, which
    starves the GPU. Use with DATASET.gpu_aug, which turns the per-crop CPU augmentation in the loaders off.
    """

    def __init__(self, cfg):
        self.spatial = bool(cfg.get("spatial_aug"))
        self.spectral = bool(cfg.get("spectral_aug"))
        self.spatial_prob = cfg.get("spatial_prob", 0.5)
        self.spectral_prob = cfg.get("spectral_prob", 0.5)
        self.scale = cfg.get("spectral_scale", 0.1)
        self.band_scale = cfg.get("spectral_band_scale", 0.05)
        self.noise_std = cfg.get("spectral_noise_std", 0.02)

    def _coin(self, n, prob, device):
        return torch.rand(n, device=device) < prob

    @torch.no_grad()
    def __call__(self, x):
        n, c = x.shape[:2]
        dev = x.device
        if self.spatial:
            assert x.shape[-1] == x.shape[-2], "rotations by 90 degrees need square crops"
            p = self.spatial_prob
            for dim, flip in ((-2, self._coin(n, p, dev)), (-1, self._coin(n, p, dev))):
                x = torch.where(flip[:, None, None, None], x.flip(dim), x)
            k = torch.where(self._coin(n, p, dev), torch.randint(1, 4, (n,), device=dev), 0)
            # select among the 3 rotations of the whole batch: costs more GPU work than indexing the selected crops,
            # but never waits for the GPU (boolean indexing would sync with the CPU 3 times a batch)
            out = x
            for kk in (1, 2, 3):
                out = torch.where((k == kk)[:, None, None, None], torch.rot90(x, kk, dims=(-2, -1)), out)
            x = out
        if self.spectral:
            p = self.spectral_prob
            # factors are 1 for the crops that are not augmented
            on = self._coin(n, p, dev).float()
            gain = 1 + on * (torch.rand(n, device=dev) * 2 - 1) * self.scale  # (n,)
            on_band = self._coin(n, p, dev).float()[:, None]
            band = 1 + on_band * (torch.rand(n, c, device=dev) * 2 - 1) * self.band_scale  # (n, c)
            x = x * (gain[:, None] * band)[:, :, None, None]
            on_noise = self._coin(n, p, dev).float()
            sigma = on_noise * torch.rand(n, device=dev) * self.noise_std
            x = x + torch.randn_like(x) * sigma[:, None, None, None]
        return x
