"""
MLflow experiment tracking (works with Databricks-hosted MLflow, a tracking server or a local folder).

Only rank 0 talks to MLflow. Every call made during training is wrapped so that a network hiccup on the
tracking server prints a warning instead of killing a multi-day run; only `start` fails loudly, so that
a wrong URI, experiment path or missing credentials show up immediately.
"""

import io
import os
import re
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
import yaml

# HeiPorSPECTRAL / Tivita: 100 bands, 500-995 nm in 5 nm steps
WAVELENGTHS = np.arange(500, 1000, 5)
# band ranges (nm) averaged into the pseudo-RGB channels
RGB_BANDS_NM = {"r": (600, 700), "g": (530, 580), "b": (500, 530)}


def flatten_dict(d, prefix=""):
    """{"MODEL": {"depth": 14}} -> {"MODEL.depth": 14}"""
    out = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten_dict(value, prefix=f"{name}."))
        else:
            out[name] = value
    return out


def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True, timeout=10).stdout
    except Exception:
        return None


# --------------------------------------------------------------------------------------------------
# Sample reconstructions
# --------------------------------------------------------------------------------------------------


def pseudo_rgb(cubes, ref=None, gamma=0.5):
    """
    (N, C, H, W) cubes -> (N, H, W, 3) float RGB in [0, 1] by averaging bands per channel.
    Scaled per sample by the 99th percentile of `ref` (default: `cubes`), so that original and
    reconstruction of the same crop share one colour scale.
    """
    cubes = cubes.float().cpu()
    ref = cubes if ref is None else ref.float().cpu()

    def to_rgb(x):
        if x.shape[1] != len(WAVELENGTHS):  # unknown band layout: thirds of the spectrum
            return torch.stack([c.mean(dim=1) for c in reversed(torch.tensor_split(x, 3, dim=1))], dim=-1)
        chans = []
        for lo, hi in (RGB_BANDS_NM[k] for k in "rgb"):
            sel = torch.from_numpy((WAVELENGTHS >= lo) & (WAVELENGTHS < hi))
            chans.append(x[:, sel].mean(dim=1))
        return torch.stack(chans, dim=-1)

    rgb, rgb_ref = to_rgb(cubes), to_rgb(ref)
    scale = torch.quantile(rgb_ref.flatten(1), 0.99, dim=1).clamp_min(1e-8)[:, None, None, None]
    return (rgb / scale).clamp(0, 1).pow(gamma).numpy()


def _patch_mask_to_pixels(mask, grid, patch):
    """(N, L) patch mask (1 = masked) -> (N, H, W) pixel mask."""
    m = mask.reshape(-1, grid, grid)
    return m.repeat_interleave(patch, dim=1).repeat_interleave(patch, dim=2)


@torch.no_grad()
def reconstruct_samples(model, samples, mask_ratio, seed=0):
    """
    Runs the (unwrapped) MAE on the fixed samples with a fixed mask. Returns a dict of CPU tensors:
    original, recon (pred only), pasted (visible patches from the original) and the pixel mask.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    x = samples.to(device, non_blocking=True).float()
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)  # same mask every epoch, so the images are comparable
        _, pred, mask = model(x, mask_ratio=mask_ratio)
    model.train(was_training)

    recon = model.unpatchify(pred)
    patch = model.patch_embed.patch_size[0]
    pix_mask = _patch_mask_to_pixels(mask, x.shape[-1] // patch, patch)  # (N, H, W)
    m = pix_mask[:, None]
    pasted = x * (1 - m) + recon * m

    return {
        "original": x.cpu(),
        "recon": recon.cpu(),
        "pasted": pasted.cpu(),
        "mask": pix_mask.cpu(),
    }


def _fig_to_array(fig):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def render_reconstruction_grid(out, title):
    """One row per sample: original | masked input | reconstruction | recon + visible | error map."""
    from matplotlib.figure import Figure

    orig, recon, pasted, mask = out["original"], out["recon"], out["pasted"], out["mask"]
    rgb_orig = pseudo_rgb(orig)
    rgb_recon = pseudo_rgb(recon, ref=orig)
    rgb_pasted = pseudo_rgb(pasted, ref=orig)
    rgb_masked = rgb_orig.copy()
    rgb_masked[mask.numpy().astype(bool)] = 0.5  # masked patches in grey
    err = (recon - orig).abs().mean(dim=1).numpy()  # mean absolute error over the bands
    vmax = float(np.quantile(err, 0.99)) or 1.0

    cols = ["original", "masked input", "reconstruction", "recon + visible", "|error| (band mean)"]
    n = orig.shape[0]
    fig = Figure(figsize=(len(cols) * 1.8 + 0.6, n * 1.8 + 0.4), dpi=100, layout="constrained")
    axes = fig.subplots(n, len(cols), squeeze=False)
    for i in range(n):
        for j, img in enumerate([rgb_orig[i], rgb_masked[i], rgb_recon[i], rgb_pasted[i]]):
            axes[i, j].imshow(img, interpolation="nearest")
        im = axes[i, 4].imshow(err[i], cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
    for j, title in enumerate(cols):
        axes[0, j].set_title(title, fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes[:, 4].tolist(), shrink=0.6)
    fig.suptitle(title, fontsize=10)
    return _fig_to_array(fig)


def render_spectra(out, title):
    """Per sample: spectrum of one masked pixel and the mean over all masked pixels, true vs reconstructed."""
    from matplotlib.figure import Figure

    orig, recon, mask = out["original"], out["recon"], out["mask"]
    n, c, h, w = orig.shape
    wl = WAVELENGTHS if c == len(WAVELENGTHS) else np.arange(c)
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    fig = Figure(figsize=(ncols * 3.2, nrows * 2.4 + 0.4), dpi=100)
    axes = fig.subplots(nrows, ncols, squeeze=False)
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis("off")
            continue
        m = mask[i].bool()
        if not m.any():
            continue
        # the masked pixel closest to the crop centre (deterministic, as the mask is fixed)
        dist = (yy - h / 2) ** 2 + (xx - w / 2) ** 2
        dist[~m] = float("inf")
        py, px = divmod(int(dist.argmin()), w)
        ax.plot(wl, orig[i, :, py, px], color="C0", lw=1.2, label="pixel true")
        ax.plot(wl, recon[i, :, py, px], color="C0", lw=1.2, ls="--", label="pixel recon")
        ax.plot(wl, orig[i][:, m].mean(dim=1), color="C1", lw=1.0, label="masked mean true")
        ax.plot(wl, recon[i][:, m].mean(dim=1), color="C1", lw=1.0, ls="--", label="masked mean recon")
        ax.set_title(f"sample {i} (pixel {py},{px})", fontsize=8)
        ax.tick_params(labelsize=7)
    axes.flat[0].legend(fontsize=6)
    fig.supxlabel("wavelength [nm]" if c == len(WAVELENGTHS) else "band", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _fig_to_array(fig)


# --------------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------------


def checkpoint_state(model, optimizer, epoch, cfg, global_step, run_id=None, split=None, best=None):
    """
    Everything needed to resume (`--resume`) or to run inference. `state["model"]` is the bare MAESTER
    state dict; `epoch` is the last completed epoch. `best` = {"metric", "value", "epoch"}: the best held-out
    result so far (for the best checkpoint and early stopping after a resume).
    """
    return {
        "epoch": epoch,
        "global_step": global_step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": cfg,
        "mlflow_run_id": run_id,
        "split": split,
        "best": best,
    }


# --------------------------------------------------------------------------------------------------
# Tracker
# --------------------------------------------------------------------------------------------------


class Tracker:
    """
    Thin wrapper around MLflow for the training loop. Inactive (all methods no-ops) on ranks != 0 or when
    LOGGING.mlflow is false; checkpoints are still written locally by rank 0 in that case.
    """

    def __init__(self, cfg, args, rank):
        self.cfg = cfg
        self.log_cfg = cfg.get("LOGGING", {})
        self.args = args
        self.rank = rank
        self.active = rank == 0 and bool(self.log_cfg.get("mlflow", False))
        self.run_id = None
        self.run_dir = None  # <output_dir>/<run folder>, set by `start` on rank 0
        self._client = None
        self._uploader = ThreadPoolExecutor(max_workers=1) if rank == 0 else None
        self._pending = []

    # -- lifecycle ---------------------------------------------------------------------------------

    @property
    def ckpt_dir(self):
        return self.run_dir / "checkpoints"

    def start(self, world_size, resume_run_id=None, resume_epoch=None):
        """Starts (or resumes) the MLflow run and sets up the run's output folder."""
        run_name = self._start_mlflow(world_size, resume_run_id, resume_epoch) if self.active else None
        if self.rank != 0:
            return
        if self.args.resume:
            # a resumed run keeps writing into the folder of the checkpoint it started from
            ckpt = Path(self.args.resume).resolve()
            self.run_dir = ckpt.parent.parent if ckpt.parent.name == "checkpoints" else ckpt.parent
        else:
            # e.g. outputs/2026-11-20_13-05-12_bright-owl-42_e31d88f7
            parts = [time.strftime("%Y-%m-%d_%H-%M-%S"), run_name or self.log_cfg.get("run_name")]
            parts.append(self.run_id[:8] if self.run_id else None)
            name = "_".join(re.sub(r"[^\w.-]+", "-", str(p)) for p in parts if p)
            self.run_dir = Path(self.args.output_dir) / name
            self.run_dir.mkdir(parents=True, exist_ok=False)
            (self.run_dir / "config.yaml").write_text(yaml.safe_dump(self.cfg, sort_keys=False))
            if self.active:
                import mlflow

                self._safe(mlflow.set_tag, "output_dir", self._host_path(self.run_dir))
        print(f"Output folder: {self._host_path(self.run_dir)}", flush=True)

    def _host_path(self, path):
        """
        Where `path` (inside --output_dir) is on the host. In a container --output_dir is a mount, e.g.
        /app/outputs, and $HOST_OUTPUT_DIR (set by scripts/hare_train.sh / docker-compose.yml) is its host folder.
        """
        path = Path(path).resolve()
        host_root = os.environ.get("HOST_OUTPUT_DIR")
        if host_root:
            try:
                return str(Path(host_root) / path.relative_to(Path(self.args.output_dir).resolve()))
            except ValueError:
                pass
        return str(path)

    def _start_mlflow(self, world_size, resume_run_id, resume_epoch):
        """Returns the run name."""
        import mlflow

        tracking_uri = self.log_cfg.get("tracking_uri") or "databricks"
        host = os.environ.get("DATABRICKS_HOST", "")
        if tracking_uri.startswith("databricks") and urlparse(host).path.strip("/"):
            u = urlparse(host)
            raise ValueError(
                f"DATABRICKS_HOST must be the workspace URL only ({u.scheme}://{u.netloc}), not a page in it: {host}"
            )
        mlflow.set_tracking_uri(tracking_uri)
        experiment = self.log_cfg.get("experiment") or os.environ.get("MLFLOW_EXPERIMENT_NAME")
        if not experiment:
            raise ValueError(
                "LOGGING.experiment is not set. For Databricks use a workspace path such as "
                "'/Users/<your-user>/medical-mae' (or set MLFLOW_EXPERIMENT_NAME)."
            )
        mlflow.set_experiment(experiment)
        if resume_run_id:
            # continue the same run: metrics, images and checkpoints carry on where they stopped
            run = mlflow.start_run(
                run_id=resume_run_id, log_system_metrics=bool(self.log_cfg.get("system_metrics", True))
            )
            self.run_id = run.info.run_id
            self._client = mlflow.MlflowClient()
            mlflow.set_tag(f"resumed.after_epoch_{resume_epoch}", os.uname().nodename)
            print(f"Resuming MLflow run {self.run_id} ({mlflow.get_tracking_uri()})", flush=True)
            return run.info.run_name
        run = mlflow.start_run(
            run_name=self.log_cfg.get("run_name"),
            log_system_metrics=bool(self.log_cfg.get("system_metrics", True)),
            tags={
                "world_size": str(world_size),
                "gpus": self.args.gpus,
                "host": os.uname().nodename,
                "git.dirty": str(bool(_git("status", "--porcelain"))),
            },
        )
        self.run_id = run.info.run_id
        self._client = mlflow.MlflowClient()
        print(f"MLflow run {self.run_id} ({mlflow.get_tracking_uri()}, experiment {experiment})", flush=True)

        params = flatten_dict(self.cfg)
        params.update(
            {
                "world_size": world_size,
                "global_batch_size": self.cfg["DATASET"]["batch_size"] * world_size,
                "config_file": os.path.join(self.args.model_config_dir, self.args.model_config_name),
                "python": sys.version.split()[0],
                "torch": torch.__version__,
            }
        )
        mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        mlflow.log_text(yaml.safe_dump(self.cfg, sort_keys=False), "config/config.yaml")
        diff = _git("diff", "HEAD")
        if diff:
            mlflow.log_text(diff, "code/git_diff.patch")
        env = _git("rev-parse", "--show-toplevel")
        if env and (Path(env.strip()) / "uv.lock").exists():
            mlflow.log_artifact(str(Path(env.strip()) / "uv.lock"), "code")
        return run.info.run_name

    def end(self, status="FINISHED"):
        if self._uploader is not None:
            for fut in self._pending:  # wait for checkpoint uploads
                try:
                    fut.result()
                except Exception:
                    traceback.print_exc()
            self._uploader.shutdown()
        if self.active:
            import mlflow

            self._safe(mlflow.end_run, status=status)

    # -- logging -----------------------------------------------------------------------------------

    def _safe(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # never let tracking take down the training
            print(f"WARNING: MLflow call {getattr(fn, '__name__', fn)} failed: {e!r}", flush=True)

    def log_model_info(self, model):
        if not self.active:
            return
        import mlflow

        n_total = sum(p.numel() for p in model.parameters())
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_enc = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("decoder", "mask_token")))
        self._safe(
            mlflow.log_params,
            {"params_total": n_total, "params_trainable": n_train, "params_encoder": n_enc},
        )
        self._safe(mlflow.log_text, f"{model}\n\ntotal {n_total:,} | encoder {n_enc:,}\n", "model/summary.txt")

    def log_split(self, split, split_file):
        """The split file as artifact plus the image counts as parameters (new runs only)."""
        if not self.active or split is None:
            return
        import mlflow

        self._safe(mlflow.log_dict, split, "data/split.json")
        self._safe(
            mlflow.log_params,
            {"split_file": split_file, **{f"n_images.{k}": v for k, v in split["n_images"].items()}},
        )

    def log_metrics(self, metrics, step):
        if not self.active:
            return
        import mlflow

        self._safe(mlflow.log_metrics, metrics, step=step)

    def log_samples(self, model, samples, mask_ratio, epoch, name):
        """Reconstructs fixed crops and logs the image grid and spectra plot under `reconstructions_<name>`."""
        if not self.active or samples is None:
            return
        import mlflow

        def _do():
            out = reconstruct_samples(model, samples, mask_ratio)
            title = f"{name}, epoch {epoch}"
            mlflow.log_image(render_reconstruction_grid(out, title), key=f"reconstructions_{name}", step=epoch)
            mlflow.log_image(render_spectra(out, title), key=f"spectra_{name}", step=epoch)

        self._safe(_do)

    def save_checkpoint(self, state, epoch):
        """
        Rank 0: writes `<ckpt_dir>/epoch_XXXX.pt`, uploads it to the run's `checkpoints/` artifacts in the
        background (so the other ranks are not held up), then keeps it locally as `latest.pt`.
        """
        if self.rank != 0:
            return
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = self.ckpt_dir / f"epoch_{epoch:04d}.pt"
        buf = io.BytesIO()
        torch.save(state, buf)  # serialise now, before the weights change in the next step
        path.write_bytes(buf.getbuffer())
        print("Saving checkpoint:", self._host_path(path), flush=True)

        def _upload():
            if self.active:
                self._safe(self._client.log_artifact, self.run_id, str(path), "checkpoints")
            os.replace(path, self.ckpt_dir / "latest.pt")

        self._pending = [f for f in self._pending if not f.done()]
        self._pending.append(self._uploader.submit(_upload))

    def save_latest_checkpoint(self, state):
        """
        Rank 0: overwrites `<ckpt_dir>/latest.pt` locally (no upload), so that a killed run (e.g. by the host's OOM
        killer) can be resumed with --resume without losing more than LOGGING.latest_every epochs.
        """
        if self.rank != 0:
            return
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        # write under a temporary name first: a kill during the write never leaves a broken latest.pt behind
        tmp = self.ckpt_dir / "latest.pt.tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.ckpt_dir / "latest.pt")

    def save_best_checkpoint(self, state):
        """
        Rank 0: writes `<ckpt_dir>/best.pt` (overwritten at every improvement) and uploads it to the run's
        `checkpoints/` artifacts in the background, where it also replaces the previous best.
        """
        if self.rank != 0:
            return
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        torch.save(state, buf)
        data = bytes(buf.getbuffer())
        print(f"Saving best checkpoint (epoch {state['epoch']}):", self._host_path(self.ckpt_dir / "best.pt"), flush=True)

        def _write_and_upload():
            # write under a temporary name first: an interrupted write never leaves a broken best.pt behind
            tmp = self.ckpt_dir / "best.pt.tmp"
            tmp.write_bytes(data)
            os.replace(tmp, self.ckpt_dir / "best.pt")
            if self.active:
                self._safe(self._client.log_artifact, self.run_id, str(self.ckpt_dir / "best.pt"), "checkpoints")

        self._pending = [f for f in self._pending if not f.done()]
        self._pending.append(self._uploader.submit(_write_and_upload))

    def set_tags(self, tags):
        if not self.active:
            return
        import mlflow

        self._safe(mlflow.set_tags, tags)
