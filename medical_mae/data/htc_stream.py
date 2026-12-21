"""
htc-based streaming loader (https://github.com/IMSY-DKFZ/htc)

htc reads the cubes (L1 blosc or raw SpecCube.dat) and lets all DataLoader workers write
into shared, pinned ring buffers which are copied to the GPU as one batch. Since decompressing a
cube is the expensive part, many random crops are taken from every cube that is read.
htc's own DatasetPatchStream only samples around annotated pixels, which is not wanted for MAE
pretraining, hence this small subclass that samples crops uniformly over the whole image.
"""

import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from htc.models.common.HTCDatasetStream import HTCDatasetStream
from htc.models.common.StreamDataLoader import StreamDataLoader
from htc.utils.Config import Config
from monai.utils import convert_to_tensor

from medical_mae.data.transforms import build_augs


class HeiPorSpectralStream(HTCDatasetStream):
    """
    Infinite stream of random (100, vol_size, vol_size) float32 crops from the L1 or raw cubes. Use with
    `build_stream_loader`, which returns batches as dicts with a "features" tensor
    already on the GPU.
    """

    def __init__(self, paths, cfg, htc_config):
        self.cfg = cfg
        self.vol_size = cfg["vol_size"]
        self.crop_size = cfg.get("crop_size") or self.vol_size
        self.scale = cfg.get("scale", 1.0)
        self.patches_per_image = cfg.get("patches_per_image", 16)
        self.cube_pool = max(cfg.get("cube_pool", 1), 1)
        # gpu_aug: the workers only copy the crop as stored, (height, width, channels) in the cube's dtype; the
        # conversion, scaling, resizing and augmentation happen per batch on the GPU (see StreamBatchPrep). Moving
        # the channels first and converting to float32 on the CPU cost ~30x more than the copy itself
        self.gpu_aug = bool(cfg.get("gpu_aug"))
        self.stored_dtype = torch.float16 if cfg.get("source", "L1") == "L1" else torch.float32
        super().__init__(paths, train=True, config=htc_config)
        # Built lazily in each worker (see reseed) so that MONAI's random state differs per worker
        self.spatial_aug = None
        self.spectral_aug = None

    def reseed(self, seed):
        if self.cfg.get("gpu_aug"):
            return  # augmented per batch on the GPU (transforms.BatchAugment)
        self.spatial_aug, self.spectral_aug = build_augs(self.cfg)
        for aug in (self.spatial_aug, self.spectral_aug):
            if aug is not None:
                aug.set_random_state(seed=seed % 2**32)

    def n_image_elements(self):
        return self.patches_per_image

    def iter_samples(self):
        # Every worker keeps `cube_pool` decoded cubes and takes each crop from a random one of them. Reading a cube
        # is by far the most expensive step, so many crops (patches_per_image) are cut from every cube; the pool keeps
        # those crops from arriving in runs of the same cube, so that a batch mixes crops of many images.
        size = self.crop_size
        paths = self._iter_paths()  # endless, reshuffled every epoch
        pool = []  # [path_index, cube, crops left]
        worker_index = None
        while True:
            while len(pool) < self.cube_pool:
                worker_index, path_index = next(paths)
                cube = self.read_experiment(self.paths[path_index])["features"]  # (480, 640, 100), float16 (L1) or float32 (raw)
                pool.append([path_index, cube, self.patches_per_image])
            j = torch.randint(0, len(pool), (1,)).item()
            path_index, cube, _ = pool[j]
            pool[j][2] -= 1
            if pool[j][2] == 0:
                pool.pop(j)

            height, width, _ = cube.shape
            top = torch.randint(0, height - size + 1, (1,)).item()
            left = torch.randint(0, width - size + 1, (1,)).item()
            if self.gpu_aug:
                yield {
                    "features": cube[top : top + size, left : left + size],
                    "image_index": path_index,
                    "worker_index": worker_index,
                }
                continue
            sample = cube[top : top + size, left : left + size].permute(2, 0, 1).float()
            if self.scale != 1.0:
                sample = sample * self.scale
            if size != self.vol_size:
                sample = F.interpolate(
                    sample[None], size=(self.vol_size, self.vol_size), mode="bilinear", align_corners=False
                )[0]
            if self.spatial_aug is not None:
                sample = self.spatial_aug(sample)
            if self.spectral_aug is not None:
                sample = self.spectral_aug(sample)

            yield {
                "features": convert_to_tensor(sample, track_meta=False),
                "image_index": path_index,
                "worker_index": worker_index,
            }

    def _add_shared_resources(self):
        self._add_image_index_shared()
        n_channels = self.config["input/n_channels"]
        if self.gpu_aug:
            self._add_tensor_shared("features", self.stored_dtype, self.crop_size, self.crop_size, n_channels)
        else:
            self._add_tensor_shared("features", torch.float32, n_channels, self.vol_size, self.vol_size)


class StreamBatchPrep:
    """
    With gpu_aug: turns a batch of raw crops from HeiPorSpectralStream, (batch, crop_size, crop_size, channels) in
    the cube's dtype, into the model input on the GPU: (batch, channels, vol_size, vol_size) float32, multiplied by
    `scale` and resized to vol_size, exactly as the workers do it without gpu_aug.
    """

    def __init__(self, cfg):
        self.scale = cfg.get("scale", 1.0)
        self.vol_size = cfg["vol_size"]

    @torch.no_grad()
    def __call__(self, x):
        x = x.permute(0, 3, 1, 2).float()
        if self.scale != 1.0:
            x = x * self.scale
        if x.shape[-1] != self.vol_size:
            x = F.interpolate(x, size=(self.vol_size, self.vol_size), mode="bilinear", align_corners=False)
        return x.contiguous()


class AsyncStreamDataLoader(StreamDataLoader):
    """
    htc's StreamDataLoader without its `torch.cuda.synchronize()` before every batch.

    htc waits for the GPU to finish *everything* queued (the whole previous training step) so that the workers cannot
    overwrite a pinned buffer slot while it is still being copied to the GPU. That also stops the CPU from queueing the
    next step while the GPU computes, so every step's CPU time (collecting the workers' batch parts, launching the
    kernels) left the GPU idle: ~55-65% utilisation with the workers keeping up. Here each batch is copied on its own
    CUDA stream and only that copy is waited for, which gives the same guarantee for the buffer slot.
    """

    def __iter__(self):
        self.dataset.shuffle_paths()  # as htc: shuffle the paths at the start of every epoch
        loader_it = iter(self.dataloader)
        copy_stream = torch.cuda.Stream()
        for _ in range(self.n_batches):
            with torch.cuda.stream(copy_stream):
                batch = (
                    self._next_batch_single(loader_it)
                    if self.single_mode
                    else self._next_batch_collaborative(loader_it)
                )
            # once the copy is done the workers may refill the slot; the GPU keeps computing meanwhile
            copy_stream.synchronize()
            compute = torch.cuda.current_stream()
            compute.wait_stream(copy_stream)
            for value in batch.values():
                if isinstance(value, torch.Tensor) and value.is_cuda:
                    value.record_stream(compute)  # allocated on copy_stream, used on the compute stream
            yield batch


def _stream_worker_init(worker_id):
    import blosc

    # blosc decompresses with one thread per core by default; with many workers that oversubscribes the CPUs
    blosc.set_nthreads(2)
    info = torch.utils.data.get_worker_info()
    seed = info.seed % 2**32
    random.seed(seed)
    np.random.seed(seed)
    info.dataset.reseed(seed)


def build_stream_loader(cfg, rank=0, world_size=1, images=None):
    """
    Builds the htc StreamDataLoader for HeiPorSPECTRAL pretraining.

    The images are split across the DDP ranks (every rank gets its own disjoint subset). One epoch
    yields `epoch_size` crops per rank; by default ceil(images / world_size) * `patches_per_image`
    (identical on all ranks, so that DDP stays in step), rounded up to a multiple of the batch size.

    cfg keys: root, source ("L1" or "raw"), l1_dir (L1 only), l1_normalize (raw only), subjects, vol_size, crop_size,
    scale, patches_per_image, cube_pool, spatial_aug/spectral_aug
    (and their parameters), gpu_aug (augment on the GPU instead, see `build_dataloader`), batch_size, num_workers, prefetch_factor, timeout, epoch_size.
    batch_size must be divisible by num_workers.
    images: optional list of image names to train on (e.g. the train split); default all images.
    """
    source = cfg.get("source", "L1")
    if source not in ("L1", "raw"):
        raise ValueError(f"Unknown source {source!r}, expected 'L1' or 'raw'")

    root = Path(cfg["root"]).resolve()
    # htc finds the dataset (and its intermediates/preprocessing/L1 folder) via this variable. An existing
    # value pointing elsewhere would make htc read the cubes from a different folder than the one listed here
    env_root = os.environ.setdefault("PATH_Tivita_HeiPorSPECTRAL", str(root))
    if Path(env_root.split(":")[0]).expanduser().resolve() != root:
        raise ValueError(f"PATH_Tivita_HeiPorSPECTRAL={env_root} does not match DATASET.root={root}")
    from htc.tivita.DataPath import DataPath

    paths = list(DataPath.iterate(root / "data"))
    if images is not None:
        images = set(images)
        paths = [p for p in paths if p.image_name() in images]
    subjects = cfg.get("subjects")
    if subjects:
        paths = [p for p in paths if p.subject_name in set(subjects)]
    if not paths:
        raise FileNotFoundError(f"No HeiPorSPECTRAL images found under {root} (subjects={subjects})")
    # All ranks must run the same number of steps per epoch (otherwise DDP hangs at the end of the epoch),
    # so the default epoch size is based on the largest per-rank share, not on this rank's share
    images_per_rank = math.ceil(len(paths) / world_size)
    paths = sorted(paths, key=lambda p: p.image_name())[rank::world_size]
    if not paths:
        raise ValueError(f"Fewer images than DDP ranks (world_size={world_size})")

    batch_size = cfg["batch_size"]
    num_workers = max(cfg["num_workers"], 1)  # htc's stream loader needs at least one worker
    epoch_size = cfg.get("epoch_size") or images_per_rank * cfg.get("patches_per_image", 16)
    if source == "L1":
        # intermediates/preprocessing/L1/<image_name>.blosc, float16, already L1-normalised. htc also accepts an
        # absolute folder here, e.g. a copy of the L1 folder on local disk (scripts/cache_l1.sh)
        l1_dir = cfg.get("l1_dir")
        if l1_dir and not Path(l1_dir).is_dir():
            raise FileNotFoundError(f"DATASET.l1_dir={l1_dir} does not exist (see scripts/cache_l1.sh)")
        source_config = {
            "input/preprocessing": str(Path(l1_dir).resolve()) if l1_dir else "L1",
            # load the cubes as stored: float32 would only double the RAM of every pooled cube (each crop is
            # converted to float32 in iter_samples anyway) and makes htc warn about the lost precision
            "input/features_dtype": "float16",
        }
    else:
        # data/subjects/<subject>/<timestamp>/<timestamp>_SpecCube.dat via htc's read_tivita_hsi, float32
        source_config = {
            "input/normalization": "L1" if cfg.get("l1_normalize", True) else None,
            "input/features_dtype": "float32",
        }
    htc_config = Config({
        **source_config,
        "input/n_channels": 100,
        "input/no_labels": True,
        "input/epoch_size": epoch_size,
        "dataloader_kwargs/batch_size": batch_size,
        "dataloader_kwargs/num_workers": num_workers,
        "dataloader_kwargs/prefetch_factor": cfg.get("prefetch_factor", 2),
        # seconds the main process waits for a batch part before raising (0 = wait forever)
        "dataloader_kwargs/timeout": cfg.get("timeout", 0),
    })

    dataset = HeiPorSpectralStream(paths, cfg, htc_config)
    # async_loader: false = htc's own StreamDataLoader (synchronises the GPU before every batch)
    loader_cls = AsyncStreamDataLoader if cfg.get("async_loader", True) else StreamDataLoader
    loader = loader_cls(
        dataset,
        htc_config,
        # Python 3.14 defaults to forkserver, which would re-import the training script in every worker
        multiprocessing_context="fork",
        worker_init_fn=_stream_worker_init,
    )
    # for the per-step learning rate schedule (the epoch is rounded up to whole batches)
    loader.steps_per_epoch = math.ceil(epoch_size / batch_size)
    return loader
