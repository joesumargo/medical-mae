import os
import torch.distributed as dist
import torch.utils.data.distributed
from model import *
from dataset import *  # registers the dataset and transform plugins
import numpy
import random
import argparse
from torch.utils.data import DataLoader
from monai.data.utils import set_rnd
from torch.utils.data.distributed import DistributedSampler
from pretrain_engine import set_deterministic
from utils import get_plugin, read_yaml, save_checkpoint


parser = argparse.ArgumentParser(description="MAESTER Training")
parser.add_argument("--model_config_dir", default="./configs", type=str)
parser.add_argument("--model_config_name", default="default.yaml", type=str)
parser.add_argument("--dist_backend", default="nccl", type=str, help="")
parser.add_argument("--world_size", default=2, type=int, help="")
parser.add_argument("--init_method", default="tcp://127.0.0.1:56079", type=str, help="")
parser.add_argument("--logdir", default="./checkpoints", type=str, help="log directory")

print("Starting...", flush=True)
args = parser.parse_args()
os.makedirs(args.logdir, exist_ok=True)
set_deterministic()
cfg = read_yaml(os.path.join(args.model_config_dir, args.model_config_name))
print("model_config:", cfg, flush=True)

ngpus_per_node = torch.cuda.device_count()
# default to 0 so that a single process also runs outside of SLURM (with --world_size 1)
current_device = local_rank = int(os.environ.get("SLURM_LOCALID", 0))
rank = int(os.environ.get("SLURM_NODEID", 0)) * ngpus_per_node + local_rank
torch.cuda.set_device(local_rank)  # device index is per node, the rank is global

dist.init_process_group(
    backend=args.dist_backend,
    init_method=args.init_method,
    world_size=args.world_size,
    rank=rank,
)
print(f"From Rank: {rank}, ==> Process group ready!", flush=True)
print(f"From Rank: {rank}, ==> Building model..")
model = get_plugin("model", cfg["MODEL"]["name"])(cfg["MODEL"]).cuda()

model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[current_device])
model.embed_dim = cfg["MODEL"]["embed_dim"]
# all ranks share the seed up to here so that they start from identical weights;
# from now on each rank needs its own random stream (e.g. for the masking noise)
set_deterministic(42 + rank)
print(f"From Rank: {rank}, ==> Model ready!", flush=True)
print(f"From Rank: {rank}, ==> Preparing data..")

dataset = get_plugin("dataset", cfg["DATASET"]["name"])(cfg["DATASET"])


# deterministic behaviour: each worker gets its own seed (derived from the generator below),
# otherwise all workers would draw the same random crops
def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    set_deterministic(seed)
    # MONAI transforms keep their own random state, which is copied to every worker on fork
    set_rnd(torch.utils.data.get_worker_info().dataset, seed)


g = torch.Generator()
g.manual_seed(rank)

num_workers = cfg["DATASET"]["num_workers"]
sampler = DistributedSampler(dataset, shuffle=True, drop_last=True)
dataloader = DataLoader(
    dataset,
    batch_size=cfg["DATASET"]["batch_size"],
    sampler=sampler,
    num_workers=num_workers,
    pin_memory=True,
    drop_last=True,
    persistent_workers=num_workers > 0,
    # Python 3.14 defaults to forkserver, which would re-import this script in every worker
    multiprocessing_context="fork" if num_workers > 0 else None,
    worker_init_fn=seed_worker,
    generator=g,
)

optimizer = get_plugin("optim", cfg["OPTIM"]["name"])(model, cfg["OPTIM"])

print(f"From Rank: {rank}, ==> Data ready!")
engine_func = get_plugin("engine", cfg["ENGINE"]["name"])


try:
    for epoch in range(cfg["ENGINE"]["epoch"]):
        sampler.set_epoch(epoch)  # reshuffle the images every epoch
        epoch_loss = engine_func(model, dataloader, optimizer, cfg)
        if rank == 0:
            print(f"Epoch {epoch}: loss {epoch_loss:.6f}", flush=True)
        if rank == 0 and (epoch + 1) % 50 == 0:
            state_dict = model.module.state_dict()
            save_checkpoint(args.logdir, state_dict, name="latest.pt")
    print(f"From Rank: {rank}, ==> Training finished!")
finally:
    dist.destroy_process_group()
