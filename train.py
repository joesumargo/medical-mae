import argparse
import os
import socket
import tempfile
import time

from dotenv import dotenv_values

# Credentials etc. from .env next to this script (see .env.template); the shell environment wins and empty
# entries are skipped. Loaded before the other imports (some read the environment on import, e.g. mlflow)
# and before the GPU processes are started, so they inherit it.
for _key, _value in dotenv_values(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")).items():
    if _value and _key not in os.environ:
        os.environ[_key] = _value

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from medical_mae.data import build_dataloader, load_split
from medical_mae.engine import build_eval_cache, build_optimizer, evaluate, select_images, train_one_epoch
from medical_mae.models import build_model
from medical_mae.tracking import Tracker, checkpoint_state
from medical_mae.utils import read_yaml, set_deterministic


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
    parser.add_argument(
        "--output_dir",
        "--logdir",
        dest="output_dir",
        default="./outputs",
        type=str,
        help="every run gets its own folder in here (checkpoints, config)",
    )
    parser.add_argument(
        "--resume",
        default=None,
        type=str,
        help="checkpoint to continue from (e.g. outputs/<run>/checkpoints/latest.pt); its config is used, not --model_config_*",
    )
    parser.add_argument("--epochs", default=None, type=int, help="override ENGINE.epoch (e.g. to extend a resumed run)")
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
    # Every process sees all training GPUs (CUDA_VISIBLE_DEVICES is set in main) and uses cuda:<rank>. Do not hide
    # the other GPUs from a process: NCCL then cannot check whether peer-to-peer access works between them, assumes
    # it does, and fails on GPUs without P2P support (consumer cards) with "peer access is not supported".
    world_size = len(gpus)
    torch.cuda.set_device(rank)
    # TF32 tensor cores for the float32 matmuls (Ampere and newer): much faster, ample precision for training
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    set_deterministic()
    ckpt = None
    if args.resume:
        # weights_only=False: the checkpoint also holds the config and split (plain python objects)
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
    else:
        cfg = read_yaml(os.path.join(args.model_config_dir, args.model_config_name))
    if args.epochs is not None:
        cfg["ENGINE"]["epoch"] = args.epochs
    if rank == 0:
        print("model_config:", cfg, flush=True)

    dist.init_process_group(
        backend=args.dist_backend,
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=world_size,
        rank=rank,
    )
    try:
        train(rank, world_size, cfg, args, ckpt)
    finally:
        dist.destroy_process_group()


def train(rank, world_size, cfg, args, ckpt=None):
    gpu_uuid = torch.cuda.get_device_properties(rank).uuid
    gpu_id = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank]
    print(f"From Rank: {rank}, ==> Process group ready! (GPU {gpu_id}, GPU-{gpu_uuid})", flush=True)
    log_cfg = cfg.get("LOGGING", {})
    eval_cfg = cfg.get("EVAL", {})
    start_epoch = ckpt["epoch"] + 1 if ckpt else 0
    global_step = ckpt["global_step"] if ckpt else 0

    # a resumed run keeps the split it started with, even if the split file changed in the meantime
    split_file = cfg["DATASET"].get("split_file")
    split = ckpt.get("split") if ckpt else (load_split(split_file) if split_file else None)

    tracker = Tracker(cfg, args, rank)
    # rank 0 only; fails here (not hours later) on a bad URI / experiment / login
    tracker.start(world_size, resume_run_id=ckpt and ckpt.get("mlflow_run_id"), resume_epoch=start_epoch - 1)
    if not ckpt:
        tracker.log_split(split, split_file)
    status = "FAILED"
    try:
        print(f"From Rank: {rank}, ==> Building model..")
        model = build_model(cfg["MODEL"]).cuda()
        if ckpt:
            model.load_state_dict(ckpt["model"])
        else:
            tracker.log_model_info(model)

        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])
        model.embed_dim = cfg["MODEL"]["embed_dim"]
        # all ranks share the seed up to here so that they start from identical weights;
        # from now on each rank needs its own random stream (e.g. for the masking noise),
        # and a resumed run must not replay the random stream of the first epochs
        set_deterministic(42 + rank + 1000 * start_epoch)
        print(f"From Rank: {rank}, ==> Model ready!", flush=True)
        print(f"From Rank: {rank}, ==> Preparing data..")

        train_images = split["train"] if split else None
        dataloader, sampler = build_dataloader(cfg["DATASET"], rank=rank, world_size=world_size, images=train_images)
        optimizer = build_optimizer(model, cfg["OPTIM"])
        if ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])

        # fixed crops of the held-out images, read once; each rank holds its share
        eval_sets = {}
        for name in ("test", "unseen"):
            if split and split.get(name) and eval_cfg.get("every", 1):
                images = select_images(split[name], eval_cfg.get("images_per_split"))
                eval_sets[name] = build_eval_cache(
                    cfg["DATASET"], images, eval_cfg.get("crops_per_image", 2), rank=rank, world_size=world_size
                )
        # some of rank 0's held-out crops are also shown as images in MLflow
        num_samples = log_cfg.get("num_samples", 8)
        samples = {}
        for name, crops in eval_sets.items():
            if tracker.active and num_samples > 0 and crops is not None:
                idx = torch.linspace(0, len(crops) - 1, min(num_samples, len(crops))).round().long()
                samples[name] = crops[idx]
        print(f"From Rank: {rank}, ==> Data ready! (eval crops: { {k: 0 if v is None else len(v) for k, v in eval_sets.items()} })", flush=True)

        n_epochs = cfg["ENGINE"]["epoch"]
        mask_ratio = cfg["MODEL"]["mask_ratio"]
        ckpt_every = log_cfg.get("ckpt_every", 50)
        sample_every = log_cfg.get("sample_every", 50)
        eval_every = eval_cfg.get("every", 1)
        log_every_steps = log_cfg.get("log_every_steps", 0)
        run_id = tracker.run_id

        amp = cfg["ENGINE"].get("amp")

        def on_step(step, loss, grad_norm):
            tracker.log_metrics({"train/loss_step": loss, "train/grad_norm_step": grad_norm}, step=global_step + step)

        if start_epoch >= n_epochs:
            print(f"From Rank: {rank}, ==> Nothing to do: checkpoint is at epoch {start_epoch - 1} of {n_epochs} (see --epochs)")
        for epoch in range(start_epoch, n_epochs):
            last = epoch + 1 == n_epochs
            if sampler is not None:
                sampler.set_epoch(epoch)  # reshuffle the images every epoch
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            stats = train_one_epoch(
                model,
                dataloader,
                optimizer,
                mask_ratio=mask_ratio,
                # rank 0 only: the other ranks would wait for the GPU at every logged step for nothing
                step_callback=on_step if log_every_steps and tracker.active else None,
                step_callback_every=log_every_steps or 1,
                step_offset=global_step,
                amp=amp,
            )
            epoch_time = time.perf_counter() - t0
            global_step += stats["steps"]

            # loss averaged over all ranks (each rank sees different images)
            loss = torch.tensor(stats["loss"], device="cuda")
            dist.all_reduce(loss, op=dist.ReduceOp.AVG)
            metrics = {
                "train/loss": loss.item(),
                "train/grad_norm": stats["grad_norm"],
                "train/lr": optimizer.param_groups[0]["lr"],
                "perf/epoch_time_s": epoch_time,
                "perf/samples_per_s": stats["samples"] * world_size / epoch_time,
                "perf/gpu_mem_peak_gb": torch.cuda.max_memory_allocated() / 1e9,
            }
            # held-out evaluation: collective, so every rank takes part
            if eval_sets and eval_every and (epoch % eval_every == 0 or last):
                for name, crops in eval_sets.items():
                    result = evaluate(model.module, crops, mask_ratio, batch_size=eval_cfg.get("batch_size", 64))
                    metrics.update({f"{name}/loss": result["loss"], f"{name}/sam_deg": result["sam_deg"]} if result else {})

            if rank == 0:
                held_out = " ".join(f"{k} {v:.6f}" for k, v in metrics.items() if k.endswith("/loss") and k != "train/loss")
                print(f"Epoch {epoch}: loss {loss.item():.6f} {held_out} ({epoch_time:.0f} s)", flush=True)
                tracker.log_metrics(metrics, step=epoch)
                if sample_every and (epoch % sample_every == 0 or last):
                    for name, crops in samples.items():
                        tracker.log_samples(model.module, crops, mask_ratio, epoch, name)
                if (ckpt_every and (epoch + 1) % ckpt_every == 0) or last:
                    state = checkpoint_state(model.module, optimizer, epoch, cfg, global_step, run_id, split)
                    tracker.save_checkpoint(state, epoch)
        status = "FINISHED"
    except KeyboardInterrupt:
        status = "KILLED"
        raise
    finally:
        tracker.end(status)
    print(f"From Rank: {rank}, ==> Training finished!")


def check_output_dir(output_dir):
    """Fails at start-up, not at the first checkpoint, if checkpoints cannot be written to `output_dir`."""
    try:
        os.makedirs(output_dir, exist_ok=True)
        with tempfile.TemporaryFile(dir=output_dir):
            pass
    except OSError as e:
        raise SystemExit(
            f"Cannot write to --output_dir {output_dir} ({e}). On hare machines the host folder must be reserved "
            "(`hare reserve <dir>`) and mounted read/write; scripts/hare_train.sh does both."
        ) from e


def main():
    print("Starting...", flush=True)
    args = parse_args()
    check_output_dir(args.output_dir)
    gpus = resolve_gpus(args.gpus)
    port = args.port or find_free_port()
    print(f"Training on GPUs {','.join(gpus)} (port {port})", flush=True)
    # only the training GPUs, in --gpus order (rank i uses cuda:i); before CUDA is initialised, inherited by the workers
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)

    if len(gpus) == 1:
        # no extra process needed; easier to debug
        main_worker(0, gpus, port, args)
    else:
        # one fresh process per GPU ("spawn", so that no CUDA state is inherited)
        mp.spawn(main_worker, args=(gpus, port, args), nprocs=len(gpus), join=True)


if __name__ == "__main__":
    main()
