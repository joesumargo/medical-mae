from typing import Iterable

import torch


def build_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """AdamW from the OPTIM section of the config (lr, reg_w = weight decay)."""
    return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["reg_w"])


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    mask_ratio: float,
) -> float:
    """Runs one epoch of MAE pretraining and returns the mean loss."""
    step = 0
    epoch_loss = 0

    model.train()
    for batch_data in data_loader:
        optimizer.zero_grad()
        if isinstance(batch_data, dict):  # htc stream loader, already on the GPU
            batch_data = batch_data["features"]
        batch_data = batch_data.cuda(non_blocking=True)
        batch_loss, _, _ = model(batch_data, mask_ratio=mask_ratio)
        batch_loss.backward()
        optimizer.step()
        epoch_loss += batch_loss.item()
        step += 1
    if step == 0:
        raise RuntimeError("The data loader returned no batches (fewer images per GPU than batch_size?)")
    return epoch_loss / step
