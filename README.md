# medical-mae

Masked-autoencoder pretraining on hyperspectral images from the
[HeiPorSPECTRAL](https://spectralverse-heidelberg.org/HeiPorSPECTRAL/) dataset. The model takes random
80 × 80 crops with all 100 spectral channels (500–1000 nm) and learns to reconstruct masked 5 × 5 patches.

Credit to the [MAESTER paper](https://github.com/bowang-lab/MAESTER) for the base of the training code.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/) (Python 3.14, CUDA 12.8 builds of PyTorch):

```bash
uv sync
cp .env.template .env  # then fill in the Databricks credentials and MLflow experiment
```

`train.py` reads `.env` (gitignored) at start-up; variables already set in the shell take precedence.

## Code layout

```text
train.py                      entry point (one process per GPU)
configs/default.yaml          all hyperparameters
medical_mae/
├── models/mae.py             MAESTER masked autoencoder (build_model)
├── data/
│   ├── readers.py            L1 .blosc and raw SpecCube.dat readers
│   ├── transforms.py         spatial and spectral augmentations
│   ├── dataset.py            HeiPorSpectralDataset (plain PyTorch dataset)
│   ├── htc_stream.py         htc streaming loader
│   ├── split.py              train / test / unseen split
│   └── loaders.py            build_dataloader: picks one of the two from the config
├── engine/
│   ├── train.py              optimizer and train_one_epoch
│   ├── evaluate.py           held-out evaluation with fixed crops and masks
│   └── inference.py          dense per-pixel embeddings for whole cubes
├── tracking.py               MLflow logging, sample figures, checkpoints
└── utils.py                  seeding, config helpers, positional embeddings
scripts/make_split.py         creates splits/heiporspectral.json
```

## Data

Set `DATASET.root` in [configs/default.yaml](configs/default.yaml) to the unpacked `HeiPorSPECTRAL`
folder (the one containing `data/` and `intermediates/`). On our machines a copy is at
`/mnt/calabash/private/js4299/HeiPorSPECTRAL`.

`DATASET.source` picks which version of the cubes is used:

| `source` | Files | Notes |
| --- | --- | --- |
| `"L1"` (default) | `intermediates/preprocessing/L1/*.blosc` | Each pixel spectrum normalised to sum to 1, float16, 36 MB per image (208 GB total) |
| `"raw"` | `data/subjects/*/*/*_SpecCube.dat` | Camera reflectance, float32, 123 MB per image (707 GB total). L1-normalised on loading unless `l1_normalize: false` (then also set `scale: 1.0`) |

Training needs only the folder of the chosen source, plus `data/dataset_settings.json` and the
`data/subjects/` folder structure.

### Train / test / unseen split

[splits/heiporspectral.json](splits/heiporspectral.json) (set as `DATASET.split_file`) divides the 5756 images into:

| Split | Content | Measures |
| --- | --- | --- |
| `unseen` | Every image of 2 pigs that are never trained on | Generalisation to new animals |
| `test` | 10% of the (pig, organ, situs) recording groups of every other pig | Generalisation to new scenes of known animals |
| `train` | The rest | |

The camera records each organ situs 9 times within seconds (3 angles × 3 repetitions). These images are
near-duplicates, so the `test` split holds out whole groups instead of single images; otherwise the
test loss would mostly measure memorisation. The file was created with
`uv run python -m scripts.make_split --root <HeiPorSPECTRAL>` (seed 0) and should not be regenerated
for ongoing comparisons, since runs with different splits are not comparable.

## Running a training

All settings come from a YAML config (default: `configs/default.yaml`). Every run gets its own folder in `--output_dir` (see Output).

A config can start from another one with a top-level `_base_` (path relative to the config's folder) and list only
what differs; nested sections are merged key by key. [configs/large.yaml](configs/large.yaml) is an example:

```yaml
_base_: default.yaml
MODEL: {img_size: 480, decoder_embed_dim: 512}
```

Pick a config with `--model_config_name large.yaml` (or `CONFIG=large` with hare, see below). The run folder and MLflow
get the fully merged config.

Pick the GPUs with `--gpus` (ids as shown by `nvidia-smi`). One training process is started per GPU:

```bash
uv run python train.py --gpus 0                                  # single GPU
uv run python train.py --gpus 0,1,2  # three GPUs
```

`batch_size` in the config is per GPU, so three GPUs train with three times the total batch size.
If `CUDA_VISIBLE_DEVICES` is already set (e.g. by a job scheduler), the ids passed to `--gpus` index into it.

### With Docker

Needs the NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) on the host.
The container gets `.env`, mounts the dataset read-only at the same path (so `DATASET.root` still matches),
and mounts `./outputs` and `./configs`. Any arguments after `train` go to `train.py`:

```bash
export HOST_UID=$(id -u) HOST_GID=$(id -g)  # outputs/ owned by you, not root
docker compose build
docker compose run --rm train --gpus 0,1,2
DATA_ROOT=/local/HeiPorSPECTRAL docker compose run --rm train  # data elsewhere (set DATASET.root to match)
OUTPUT_DIR=/scratch/$USER/mae-runs docker compose run --rm train  # run folders elsewhere (default ./outputs)
```

The image contains no `.git`, so the MLflow `git` tags, the `git diff` artifact and the `uv.lock` artifact are not logged.

### With hare

On our GPU machines Docker is only reachable through hare, which has no `compose`. hare also only mounts a host
folder read/write if it is in your home directory or reserved with `hare reserve` (scratch storage such as
`/mnt/fast0`, reservations last 28 days). [scripts/hare_train.sh](scripts/hare_train.sh) takes care of both:

```bash
hare build -t $USER/medical-mae:latest .   # after every code change (seconds, dependencies are cached)

scripts/hare_train.sh                                                   # configs/default.yaml, GPU 0, run folders in ./outputs
CONFIG=large GPUS=0,1 scripts/hare_train.sh                             # configs/large.yaml, container mae-train-large
GPUS=0,1,2 OUTPUT_DIR=/mnt/fast0/$USER/mae-runs scripts/hare_train.sh   # any reserved / reservable folder
GPUS=0,1 OUTPUT_DIR=/mnt/fast0/$USER/mae-runs scripts/hare_train.sh --resume /mnt/fast0/$USER/mae-runs/<run>/checkpoints/latest.pt
hare logs -f mae-train-default
hare rm mae-train-default   # before starting the next one with the same NAME
```

Reading the cubes over NFS starves the GPU, so copy them to the local NVMe once (~30 min, resumable) and point the
config's `DATASET.l1_dir` at the copy; `L1_CACHE` mounts it into the container:

```bash
scripts/cache_l1.sh                                                     # -> /mnt/faster0/$USER/HeiPorSPECTRAL_L1
CONFIG=smaller_mask_small GPUS=1 scripts/hare_train.sh   # L1_CACHE defaults to /mnt/faster0/$USER/HeiPorSPECTRAL_L1
```

The script:

- reserves `OUTPUT_DIR` if no reservation covers it yet, and otherwise renews the covering reservation to the full
  28 days so that it does not run out during a long training (renew it by hand with `hare extend <dir>` for runs
  longer than that). Folders in your home directory need no reservation;
- mounts `configs/` read-only over the configs in the image (reserving or renewing it like `OUTPUT_DIR`), so editing or
  adding a config needs no rebuild, and passes `CONFIG` as `--model_config_name`;
- mounts `OUTPUT_DIR` as the container's `--output_dir` (`/app/outputs`) and passes its host path as `HOST_OUTPUT_DIR`,
  so the printed output folder, checkpoint paths and the MLflow `output_dir` tag show the host path;
- translates a host path given to `--resume` (it must be inside `OUTPUT_DIR`);
- takes further `train.py` arguments as they are, and the settings `CONFIG`, `GPUS`, `OUTPUT_DIR`, `DATA_MOUNT`, `NAME`
  (default `mae-train-$CONFIG`), `IMAGE` and `SHM_SIZE` from the environment (see the top of the script).

`train.py` checks at start-up that it can write to `--output_dir`, so a missing reservation or mount fails at once
instead of at the first checkpoint.

Details:

- Image names must start with your username.
- The image still contains a copy of `configs/` (for running it without the script); the mount hides it.
- The dataset is mounted through its parent folder: hare only mounts private data folders that are not world-executable,
  and `HeiPorSPECTRAL` itself is `drwxrwxr-x`. It is mounted at the same path, so `DATASET.root` is unchanged.
- `GPUS` are host GPU ids (as in `hare gpus`); inside the container they are renumbered from 0, which the script
  passes on as `train.py --gpus 0,1,...`.
- hare has no `--ipc host`; `--shm-size` gives the data loaders and NCCL their shared memory.
- The containers run detached. The hare client disconnects (`<<no contact with flamed>>`) after about 20 s without output,
  e.g. while building the image or loading the evaluation crops, but the build or container carries on; check with
  `hare images` / `hare ps`.

### Arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `--gpus` | `0` | Comma-separated GPU ids, e.g. `0,1,2` |
| `--model_config_dir` | `./configs` | Folder with the config file |
| `--model_config_name` | `default.yaml` | Config file name |
| `--output_dir` | `./outputs` | Parent folder of the run folders (`--logdir` is an alias) |
| `--port` | a free port | Port used by `torch.distributed` to connect the GPU processes |
| `--dist_backend` | `nccl` | `torch.distributed` backend |
| `--resume` | none | Continue from a checkpoint, e.g. `outputs/<run>/checkpoints/latest.pt` (see below) |
| `--restart_from` | none | Start a new run from a checkpoint's weights, optimizer state and epoch, with the settings of `--model_config_*` (see below) |
| `--epochs` | none | Override `ENGINE.epoch`, e.g. to extend a resumed run |

### Main config options

| Key | Meaning |
| --- | --- |
| `DATASET.loader` | `"htc"` (default): streaming loader from [imsy-htc](https://github.com/IMSY-DKFZ/htc) that takes `patches_per_image` crops from every cube it reads. `"torch"`: plain PyTorch `DataLoader`, one crop per cube read |
| `DATASET.patches_per_image` | htc loader: crops per cube read. Reading a cube is the bottleneck, so higher is faster; also sets the epoch length (see `epoch_size`) |
| `DATASET.cube_pool` | htc loader: decoded cubes each worker keeps and draws its crops from at random, so that a batch mixes crops of many images (`num_workers` × `cube_pool` images in flight, ~60 MB each) |
| `DATASET.l1_dir` | Local copy of the L1 cubes made by [scripts/cache_l1.sh](scripts/cache_l1.sh). Over NFS the loader only gets ~3-4 cubes/s and the GPU sits idle; `null` reads from `root`. Default: `/mnt/faster0/js4299/HeiPorSPECTRAL_L1` |
| `DATASET.epoch_size` | htc loader: crops per GPU per epoch. Default: images per GPU × `patches_per_image` |
| `DATASET.subjects` | Train on some pigs only, e.g. `["P086", "P087"]`; `null` for all 11 |
| `DATASET.batch_size`, `DATASET.num_workers` | Per GPU. With the htc loader, `batch_size` must be divisible by `num_workers` |
| `DATASET.spatial_aug`, `DATASET.spectral_aug` | `true`/`false`: spatial (flips, 90° rotations) and spectral (intensity, per-band gain, noise) augmentation, independent of each other |
| `DATASET.split_file` | Split file; training uses only its `train` images. `null` trains on everything and skips evaluation |
| `ENGINE.epoch` | Number of epochs; also the length of the cosine LR schedule |
| `OPTIM.lr`, `OPTIM.warmup_epochs`, `OPTIM.schedule`, `OPTIM.min_lr` | Peak learning rate, reached after a linear warmup; `"cosine"` then decays it to `min_lr` by `ENGINE.epoch` (updated every step), `"constant"` keeps it |
| `OPTIM.clip_grad` | Clips the total gradient norm before every step (`null` = off). `train/clipped_frac` shows how often it acts |
| `ENGINE.amp` | `"bf16"` (default): mixed-precision forward pass, ~2.3× faster on an RTX 3090; `null` for float32 |
| `EVAL.every`, `EVAL.images_per_split`, `EVAL.crops_per_image` | Held-out evaluation: how often, and how many fixed crops of the `test`/`unseen` images (read once at start-up, kept in memory) |
| `EVAL.monitor` | Held-out metric (default `test/loss`) for `checkpoints/best.pt` and early stopping |
| `EVAL.early_stop_patience`, `EVAL.early_stop_min_delta` | Stop when `monitor` has not dropped by `min_delta` (relative) for `patience` epochs; `0` = never |
| `MODEL.mask_ratio` | Fraction of patches that are masked |

### Output

- Rank 0 prints the mean training loss (averaged over all GPUs) and the `test`/`unseen` losses after every epoch.
  The held-out losses use the same crops and masks every epoch, so they are directly comparable over time.
- Every run writes into its own folder, named by start time, MLflow run name and run id:

  ```text
  outputs/                                       # --output_dir, gitignored
  └── 2026-11-20_13-05-12_bright-owl-42_e31d88f7/
      ├── config.yaml                            # the config the run used
      └── checkpoints/latest.pt
  ```

  The folder is printed at start-up and stored as the MLflow tag `output_dir`.
- Every `LOGGING.ckpt_every` epochs and after the last epoch, the checkpoint is written to `checkpoints/latest.pt`
  (overwritten each time; MLflow keeps every one). Whenever `EVAL.monitor` improves, the checkpoint is also written
  to `checkpoints/best.pt` (MLflow keeps only the latest best). It is a dict with `epoch`, `global_step`, `model` (the MAESTER state dict), `optimizer`,
  `config`, `split`, `best` and `mlflow_run_id`; load the weights with
  `model.load_state_dict(torch.load(path, weights_only=False)["model"])`.

### Resuming

```bash
uv run python train.py --gpus 0,1 --resume outputs/<run>/checkpoints/latest.pt
uv run python train.py --gpus 0,1 --resume outputs/<run>/checkpoints/latest.pt --epochs 500  # train for longer
```

Training continues after the checkpoint's epoch with its weights, optimizer state, config and split
(`--model_config_*` are ignored), and logs into the same MLflow run, so the curves simply continue.
New checkpoints go into the same run folder. The number of GPUs may differ from the original run.
The data order and masks after resuming differ from an uninterrupted run, so the curves are not
bit-identical. MLflow also holds every checkpoint under `checkpoints/epoch_XXXX.pt`, so a run can
be resumed on another machine after downloading one.

To change settings instead, e.g. to restart a run that diverged from its last good checkpoint with a new LR schedule,
use `--restart_from`:

```bash
uv run python train.py --gpus 0,1 --model_config_name channel_vit.yaml --restart_from outputs/<run>/checkpoints/best.pt
```

This takes the checkpoint's weights, optimizer state, epoch and split, but everything else from the given config
(`MODEL` always comes from the checkpoint, since it must match the weights). The run gets a new run folder and a new
MLflow run, tagged `restarted_from.*`, so the original curves stay as they were. The LR schedule is evaluated at the
checkpoint's epoch, so with `warmup_epochs` below it there is no second warmup.

### Experiment tracking (MLflow / Databricks)

With `LOGGING.mlflow: true` (default), rank 0 logs every run to MLflow. For Databricks, set
`DATABRICKS_HOST` and `DATABRICKS_TOKEN` (or a `~/.databrickscfg` profile) and `MLFLOW_EXPERIMENT_NAME`, a
workspace path such as `/Users/<your-user>/medical-mae`, in `.env` (see [.env.template](.env.template)).
`LOGGING.experiment` in the config overrides `MLFLOW_EXPERIMENT_NAME`. Setup errors (bad credentials, experiment path) stop the run at
start-up; later tracking errors only print a warning so that a network hiccup does not end the training.

| What | Where in the run |
| --- | --- |
| Full config (flattened), world size, global batch size, parameter counts | Parameters |
| `train/loss`, `train/grad_norm` (mean, before clipping), `train/grad_norm_max`, `train/clipped_frac`, `train/lr`, `perf/epoch_time_s`, `perf/samples_per_s`, `perf/gpu_mem_peak_gb` | Metrics, per epoch |
| `train/loss_step`, `train/grad_norm_step`, `train/lr_step` | Metrics, every `log_every_steps` steps |
| `<EVAL.monitor>_best`, e.g. `test/loss_best` | Metrics, per evaluation |
| `test/loss`, `test/sam_deg`, `unseen/loss`, `unseen/sam_deg`: masked MSE and spectral angle (degrees) on the held-out crops | Metrics, per `EVAL.every` epochs |
| Reconstructions of `num_samples` held-out crops per split (same crops and mask every epoch): pseudo-RGB original, masked input, reconstruction, reconstruction with visible patches, error map | Images tab, keys `reconstructions_test`, `reconstructions_unseen` (per `sample_every` epochs) |
| True vs reconstructed spectra of the same crops | Images tab, keys `spectra_test`, `spectra_unseen` |
| The split file and image counts per split | Artifact `data/split.json`, parameters `n_images.*` |
| Checkpoints | Artifacts, `checkpoints/epoch_XXXX.pt` and `checkpoints/best.pt` |
| Config file, `git diff` against `HEAD`, `uv.lock`, model summary | Artifacts, `config/`, `code/`, `model/` |
| CPU, RAM, disk, network and GPU usage of the rank-0 machine | System metrics (lists every GPU in the machine, not just the training ones) |

### Things to know

- **Loading speed.** Reading cubes is the bottleneck. From the network mount above, the htc loader reaches
  about 27 crops/s with L1 cubes (about 1 hour per epoch on one GPU), and raw cubes are slower still.
  Copy the data to a local disk for long runs.
- **Epoch count.** The default `ENGINE.epoch: 300` with early stopping. A 1000-epoch run at constant LR plateaued by
  epoch ~60-85 and then diverged (gradient norm 0.02 → >1000 from epoch ~91), which led to the warmup + cosine
  schedule and the gradient clipping. A training loss that is not finite stops the run.
- **htc warnings.** htc prints `Could not find the environment variable PATH_HTC_RESULTS` once per process.
  It is harmless; `.env.template` sets `PATH_HTC_RESULTS` to silence it.
