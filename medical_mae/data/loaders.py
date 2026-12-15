import torch
from monai.data.utils import set_rnd
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from medical_mae.data.dataset import HeiPorSpectralDataset
from medical_mae.data.htc_stream import StreamBatchPrep, build_stream_loader
from medical_mae.data.transforms import BatchAugment
from medical_mae.utils import set_deterministic


def build_dataloader(cfg, rank=0, world_size=1, images=None):
    """
    Training data loader for the DATASET section of the config.

    loader: "htc" uses the htc stream loader (images split across ranks, batches arrive on the GPU as
    dicts with a "features" tensor); "torch" uses a plain DataLoader over HeiPorSpectralDataset.

    Returns: (dataloader, sampler). The sampler is None for the htc loader; otherwise call
    `sampler.set_epoch(epoch)` at the start of every epoch. With gpu_aug, the loaders return unaugmented crops and
    `dataloader.gpu_augment` (else None) must be applied to every batch once it is on the GPU.

    images: optional list of image names (e.g. the train split); default all images under DATASET.root.
    """
    loader = cfg.get("loader", "torch")
    if loader not in ("htc", "torch"):
        raise ValueError(f"Unknown loader {loader!r}, expected 'htc' or 'torch'")
    dataloader, sampler = _build(loader, cfg, rank, world_size, images)
    # gpu_aug: the workers only read and crop; `dataloader.gpu_augment(batch)` augments a whole batch on the GPU
    dataloader.gpu_augment = None
    if cfg.get("gpu_aug"):
        augment = BatchAugment(cfg)
        if loader == "htc":
            # the stream delivers raw (batch, height, width, channels) crops in the cube's dtype
            prep = StreamBatchPrep(cfg)
            dataloader.gpu_augment = lambda x: augment(prep(x))
        else:
            dataloader.gpu_augment = augment
    return dataloader, sampler


def _build(loader, cfg, rank, world_size, images):
    if loader == "htc":
        return build_stream_loader(cfg, rank=rank, world_size=world_size, images=images), None

    dataset = HeiPorSpectralDataset(cfg, images=images)
    g = torch.Generator()
    g.manual_seed(rank)

    num_workers = cfg["num_workers"]
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
    dataloader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
        # Python 3.14 defaults to forkserver, which would re-import the training script in every worker
        multiprocessing_context="fork" if num_workers > 0 else None,
        worker_init_fn=seed_worker,
        generator=g,
    )
    return dataloader, sampler


# deterministic behaviour: each worker gets its own seed (derived from the DataLoader generator),
# otherwise all workers would draw the same random crops
def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    set_deterministic(seed)
    # MONAI transforms keep their own random state, which is copied to every worker on fork
    set_rnd(torch.utils.data.get_worker_info().dataset, seed)
