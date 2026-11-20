import argparse
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from medical_mae.data import build_dataloader
from medical_mae.engine import build_optimizer, train_one_epoch
from medical_mae.models import build_model
from medical_mae.utils import read_yaml, save_checkpoint, set_deterministic


def parse_args():
    parser = argparse.ArgumentParser(description="MAESTER Training")
    parser.add_argument("--model_config_dir", default="./configs", type=str)
    parser.add_argument("--model_config_name", default="default.yaml", type=str)
    parser.add_argument(
        "--gpus",
        default="0",
        type=str,
        help="Comma-separated GPU ids to train on, e.g. 0,1,2 (one process per GPU, as numbered by nvidia-smi)",
    )
    parser.add_argument("--port", default=None, type=int, help="Port for torch.distributed (default: a free port)")
    parser.add_argument("--dist_backend", default="nccl", type=str)
    parser.add_argument("--logdir", default="./checkpoints", type=str, help="log directory")
    return parser.parse_args()


def resolve_gpus(gpus_arg):
    """GPU ids as given on the command line, mapped through an existing CUDA_VISIBLE_DEVICES if set."""
    gpus = [g.strip() for g in gpus_arg.split(",") if g.strip()]
    if not gpus:
        raise ValueError("--gpus must name at least one GPU, e.g. --gpus 0")
    if len(set(gpus)) != len(gpus):
        raise ValueError(f"--gpus contains duplicates: {gpus_arg}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        visible = [v.strip() for v in visible.split(",")]
        gpus = [visible[int(g)] for g in gpus]
    return gpus


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main_worker(rank, gpus, port, args):
    """Training process for one GPU. `rank` is the index into `gpus`."""
    # Each process only sees its own GPU (as cuda:0); this must happen before CUDA is initialised
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[rank]
    world_size = len(gpus)
    torch.cuda.set_device(0)

    set_deterministic()
    cfg = read_yaml(os.path.join(args.model_config_dir, args.model_config_name))
    if rank == 0:
        print("model_config:", cfg, flush=True)

    dist.init_process_group(
        backend=args.dist_backend,
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=world_size,
        rank=rank,
    )
    try:
        train(rank, world_size, cfg, args)
    finally:
        dist.destroy_process_group()


def train(rank, world_size, cfg, args):
    gpu_uuid = torch.cuda.get_device_properties(0).uuid
    print(f"From Rank: {rank}, ==> Process group ready! (GPU {os.environ['CUDA_VISIBLE_DEVICES']}, GPU-{gpu_uuid})", flush=True)
    print(f"From Rank: {rank}, ==> Building model..")
    model = build_model(cfg["MODEL"]).cuda()

    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[0])
    model.embed_dim = cfg["MODEL"]["embed_dim"]
    # all ranks share the seed up to here so that they start from identical weights;
    # from now on each rank needs its own random stream (e.g. for the masking noise)
    set_deterministic(42 + rank)
    print(f"From Rank: {rank}, ==> Model ready!", flush=True)
    print(f"From Rank: {rank}, ==> Preparing data..")

    dataloader, sampler = build_dataloader(cfg["DATASET"], rank=rank, world_size=world_size)
    optimizer = build_optimizer(model, cfg["OPTIM"])
    print(f"From Rank: {rank}, ==> Data ready!")

    for epoch in range(cfg["ENGINE"]["epoch"]):
        if sampler is not None:
            sampler.set_epoch(epoch)  # reshuffle the images every epoch
        epoch_loss = train_one_epoch(model, dataloader, optimizer, mask_ratio=cfg["MODEL"]["mask_ratio"])
        if rank == 0:
            print(f"Epoch {epoch}: loss {epoch_loss:.6f}", flush=True)
        if rank == 0 and (epoch + 1) % 50 == 0:
            state_dict = model.module.state_dict()
            save_checkpoint(args.logdir, state_dict, name="latest.pt")
    print(f"From Rank: {rank}, ==> Training finished!")


def main():
    print("Starting...", flush=True)
    args = parse_args()
    os.makedirs(args.logdir, exist_ok=True)
    gpus = resolve_gpus(args.gpus)
    port = args.port or find_free_port()
    print(f"Training on GPUs {','.join(gpus)} (port {port})", flush=True)

    if len(gpus) == 1:
        # no extra process needed; easier to debug
        main_worker(0, gpus, port, args)
    else:
        # one fresh process per GPU ("spawn", so that no CUDA state is inherited)
        mp.spawn(main_worker, args=(gpus, port, args), nprocs=len(gpus), join=True)


if __name__ == "__main__":
    main()
