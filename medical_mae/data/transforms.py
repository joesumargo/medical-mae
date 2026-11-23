"""Augmentations for (channels, height, width) hyperspectral crops. Spatial and spectral ones are independent."""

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
