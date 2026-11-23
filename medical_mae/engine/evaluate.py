"""
Evaluation on held-out images (test / unseen split) with fixed crops and fixed masks.

Reading cubes is the slow part, so the crops are read once at start-up and kept in CPU memory (float16).
Every rank caches and evaluates its own share of the images; the results are summed over the ranks.
"""

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from medical_mae.data.dataset import FixedCropDataset


def select_images(images, n):
    """`n` images evenly spread over the sorted list (all if n is None or larger than the list)."""
    images = sorted(images)
    if n is None or n >= len(images):
        return images
    return [images[i] for i in np.linspace(0, len(images) - 1, n).round().astype(int)]


def build_eval_cache(dataset_cfg, images, crops_per_image=2, rank=0, world_size=1, seed=0):
    """
    Fixed crops of this rank's share of `images`, as a float16 CPU tensor (n_crops, C, H, W).
    The crops depend only on `seed` and the image names, not on the number of GPUs.
    """
    images = sorted(images)[rank::world_size]
    if not images:
        return None
    dataset = FixedCropDataset(dataset_cfg, images, crops_per_image=crops_per_image, seed=seed)
    num_workers = min(dataset_cfg.get("num_workers", 0), len(images))
    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=num_workers,
        # Python 3.14 defaults to forkserver, which would re-import the training script in every worker
        multiprocessing_context="fork" if num_workers > 0 else None,
    )
    return torch.cat([batch[0].half() for batch in loader])


def masked_metrics(model, x, mask_ratio):
    """
    Forward pass with the masking of `mask_ratio`. Returns pred, mask, per-sample masked MSE
    (the training loss per crop) and per-sample mean spectral angle (degrees) over the masked pixels.
    """
    _, pred, mask = model(x, mask_ratio=mask_ratio)
    target = model.patchify(x)
    per_patch = ((pred - target) ** 2).mean(dim=-1)  # (N, L)
    n_masked = mask.sum(dim=1).clamp_min(1)
    loss = (per_patch * mask).sum(dim=1) / n_masked

    # spectral angle per pixel; patchify keeps the channels last, so reshape to (N, L, p*p, C)
    c = model.in_chans
    pred_px = pred.reshape(*pred.shape[:2], -1, c)
    target_px = target.reshape(*target.shape[:2], -1, c)
    cos = torch.nn.functional.cosine_similarity(pred_px, target_px, dim=-1).clamp(-1, 1)
    sam = torch.rad2deg(torch.acos(cos)).mean(dim=-1)  # (N, L), mean over the pixels of a patch
    sam = (sam * mask).sum(dim=1) / n_masked
    return pred, mask, loss, sam


@torch.no_grad()
def evaluate(model, crops, mask_ratio, batch_size=64, seed=0, distributed=True):
    """
    Mean masked loss and spectral angle over the cached crops of all ranks. Every rank must call this
    (also with `crops=None`) when `distributed` is True. The mask of crop i is the same in every call.

    model: the bare MAESTER model (not the DDP wrapper).
    """
    device = next(model.parameters()).device
    sums = torch.zeros(3, device=device, dtype=torch.float64)  # loss, sam, count
    was_training = model.training
    model.eval()
    if crops is not None:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            for i, batch in enumerate(crops.split(batch_size)):
                torch.manual_seed(seed + i)
                x = batch.to(device, non_blocking=True).float()
                _, _, loss, sam = masked_metrics(model, x, mask_ratio)
                sums += torch.stack([loss.sum(), sam.sum(), torch.tensor(len(x), device=device)]).double()
    model.train(was_training)
    if distributed:
        dist.all_reduce(sums)
    loss_sum, sam_sum, n = sums.tolist()
    if n == 0:
        return {}
    return {"loss": loss_sum / n, "sam_deg": sam_sum / n, "n_crops": n}
