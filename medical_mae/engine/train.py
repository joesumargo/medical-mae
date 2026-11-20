from typing import Callable, Iterable

import torch


def build_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """AdamW from the OPTIM section of the config (lr, reg_w = weight decay)."""
    return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["reg_w"])


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    mask_ratio: float,
    step_callback: Callable[[int, float, float], None] | None = None,
) -> dict:
    """
    Runs one epoch of MAE pretraining.

    step_callback(step, loss, grad_norm) is called after every optimizer step (e.g. for step-level logging).

    Returns: {"loss": mean loss, "grad_norm": mean gradient norm (before the step), "steps", "samples"}.
    """
    step = 0
    samples = 0
    epoch_loss = 0.0
    epoch_grad_norm = 0.0

    model.train()
    for batch_data in data_loader:
        optimizer.zero_grad()
        if isinstance(batch_data, dict):  # htc stream loader, already on the GPU
            batch_data = batch_data["features"]
        batch_data = batch_data.cuda(non_blocking=True)
        batch_loss, _, _ = model(batch_data, mask_ratio=mask_ratio)
        batch_loss.backward()
        # total gradient norm (no clipping with max_norm=inf); identical on all ranks after the DDP all-reduce
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item()
        optimizer.step()
        loss = batch_loss.item()
        epoch_loss += loss
        epoch_grad_norm += grad_norm
        samples += batch_data.shape[0]
        step += 1
        if step_callback is not None:
            step_callback(step, loss, grad_norm)
    if step == 0:
        raise RuntimeError("The data loader returned no batches (fewer images per GPU than batch_size?)")
    return {"loss": epoch_loss / step, "grad_norm": epoch_grad_norm / step, "steps": step, "samples": samples}
