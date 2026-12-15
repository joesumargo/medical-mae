import math
from typing import Callable, Iterable

import torch

AMP_DTYPES = {None: None, "none": None, "fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def build_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """AdamW from the OPTIM section of the config (lr, reg_w = weight decay)."""
    # fused: one CUDA kernel for the whole update instead of several per parameter tensor
    fused = all(p.is_cuda for p in model.parameters())
    return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["reg_w"], fused=fused)


def lr_at(cfg: dict, epoch: float, total_epochs: int) -> float:
    """
    Learning rate at a (fractional) epoch, from the OPTIM section of the config:

    - lr: peak learning rate
    - warmup_epochs: linear warmup from 0 to `lr` over the first epochs (default 0)
    - schedule: "cosine" decays from `lr` to `min_lr` between the end of the warmup and `total_epochs`;
      "constant" (default, for configs written before the schedule existed) keeps `lr` after the warmup
    - min_lr: final learning rate of the cosine schedule (default 0)
    """
    peak = cfg["lr"]
    warmup = cfg.get("warmup_epochs", 0) or 0
    if epoch < warmup:
        return peak * epoch / warmup
    schedule = cfg.get("schedule", "constant")
    if schedule == "constant":
        return peak
    if schedule != "cosine":
        raise ValueError(f"Unknown OPTIM.schedule {schedule!r}, expected 'cosine' or 'constant'")
    min_lr = cfg.get("min_lr", 0.0)
    progress = min(max((epoch - warmup) / max(total_epochs - warmup, 1e-8), 0.0), 1.0)
    return min_lr + (peak - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    mask_ratio: float,
    step_callback: Callable[[int, float, float], None] | None = None,
    step_callback_every: int = 1,
    step_offset: int = 0,
    amp: str | None = None,
    clip_grad: float | None = None,
    lr_fn: Callable[[int], float] | None = None,
    batch_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict:
    """
    Runs one epoch of MAE pretraining.

    step_callback(step, loss, grad_norm) is called after the optimizer steps where `step_offset + step` is a multiple
    of `step_callback_every` (e.g. for step-level logging; step_offset = steps of the earlier epochs). Only those steps wait for the GPU to read the loss; the others are not synchronised.
    amp: "bf16" (or "fp16") runs the forward pass under autocast; None/"fp32" keeps everything in float32.
    clip_grad: clips the total gradient norm to this value before every step; None/0 = no clipping.
    lr_fn(step): learning rate for step `step` of this epoch (0-based), set before the optimizer step; None = keep it.
    batch_transform(batch): applied to every batch once it is on the GPU, e.g. the loader's `gpu_augment`.

    Returns: {"loss": mean loss, "grad_norm": mean gradient norm (before clipping), "grad_norm_max",
    "clipped_frac": fraction of steps whose gradient was clipped, "steps", "samples"}.
    """
    if amp not in AMP_DTYPES:
        raise ValueError(f"Unknown amp {amp!r}, expected one of {list(AMP_DTYPES)}")
    amp_dtype = AMP_DTYPES[amp]
    # fp16 needs loss scaling (bf16 has the float32 range and does not)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    step = 0
    samples = 0
    # running sums on the GPU, read once at the end of the epoch
    epoch_loss = torch.zeros((), device="cuda")
    epoch_grad_norm = torch.zeros((), device="cuda")
    epoch_grad_norm_max = torch.zeros((), device="cuda")
    epoch_clipped = torch.zeros((), device="cuda")
    max_norm = float(clip_grad) if clip_grad else float("inf")

    model.train()
    for batch_data in data_loader:
        if lr_fn is not None:
            lr = lr_fn(step)
            for group in optimizer.param_groups:
                group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        if isinstance(batch_data, dict):  # htc stream loader, already on the GPU
            batch_data = batch_data["features"]
        batch_data = batch_data.cuda(non_blocking=True)
        if batch_transform is not None:
            batch_data = batch_transform(batch_data)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            batch_loss, _, _ = model(batch_data, mask_ratio=mask_ratio)
        scaler.scale(batch_loss).backward()
        scaler.unscale_(optimizer)
        # total gradient norm before clipping (max_norm=inf only measures it); identical on all ranks after the
        # DDP all-reduce, so all ranks clip alike
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        scaler.step(optimizer)
        scaler.update()
        grad_norm = grad_norm.detach().float()
        epoch_loss += batch_loss.detach().float()
        epoch_grad_norm += grad_norm
        epoch_grad_norm_max = torch.maximum(epoch_grad_norm_max, grad_norm)
        epoch_clipped += (grad_norm > max_norm).float()
        samples += batch_data.shape[0]
        step += 1
        if step_callback is not None and (step_offset + step) % step_callback_every == 0:
            step_callback(step, batch_loss.item(), grad_norm.item())
    if step == 0:
        raise RuntimeError("The data loader returned no batches (fewer images per GPU than batch_size?)")
    return {
        "loss": epoch_loss.item() / step,
        "grad_norm": epoch_grad_norm.item() / step,
        "grad_norm_max": epoch_grad_norm_max.item(),
        "clipped_frac": epoch_clipped.item() / step,
        "steps": step,
        "samples": samples,
    }
