from typing import Callable, Iterable

import torch

AMP_DTYPES = {None: None, "none": None, "fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def build_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """AdamW from the OPTIM section of the config (lr, reg_w = weight decay)."""
    # fused: one CUDA kernel for the whole update instead of several per parameter tensor
    fused = all(p.is_cuda for p in model.parameters())
    return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["reg_w"], fused=fused)


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    mask_ratio: float,
    step_callback: Callable[[int, float, float], None] | None = None,
    step_callback_every: int = 1,
    step_offset: int = 0,
    amp: str | None = None,
) -> dict:
    """
    Runs one epoch of MAE pretraining.

    step_callback(step, loss, grad_norm) is called after the optimizer steps where `step_offset + step` is a multiple
    of `step_callback_every` (e.g. for step-level logging; step_offset = steps of the earlier epochs). Only those steps wait for the GPU to read the loss; the others are not synchronised.
    amp: "bf16" (or "fp16") runs the forward pass under autocast; None/"fp32" keeps everything in float32.

    Returns: {"loss": mean loss, "grad_norm": mean gradient norm (before the step), "steps", "samples"}.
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

    model.train()
    for batch_data in data_loader:
        optimizer.zero_grad(set_to_none=True)
        if isinstance(batch_data, dict):  # htc stream loader, already on the GPU
            batch_data = batch_data["features"]
        batch_data = batch_data.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            batch_loss, _, _ = model(batch_data, mask_ratio=mask_ratio)
        scaler.scale(batch_loss).backward()
        scaler.unscale_(optimizer)
        # total gradient norm (no clipping with max_norm=inf); identical on all ranks after the DDP all-reduce
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
        scaler.step(optimizer)
        scaler.update()
        epoch_loss += batch_loss.detach().float()
        epoch_grad_norm += grad_norm.detach().float()
        samples += batch_data.shape[0]
        step += 1
        if step_callback is not None and (step_offset + step) % step_callback_every == 0:
            step_callback(step, batch_loss.item(), grad_norm.item())
    if step == 0:
        raise RuntimeError("The data loader returned no batches (fewer images per GPU than batch_size?)")
    return {
        "loss": epoch_loss.item() / step,
        "grad_norm": epoch_grad_norm.item() / step,
        "steps": step,
        "samples": samples,
    }
