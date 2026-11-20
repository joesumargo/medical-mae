# medical-mae

Masked-autoencoder pretraining on hyperspectral images from the
[HeiPorSPECTRAL](https://spectralverse-heidelberg.org/HeiPorSPECTRAL/) dataset. The model takes random
80 × 80 crops with all 100 spectral channels (500–1000 nm) and learns to reconstruct masked 5 × 5 patches.

Credit to the [MAESTER paper](https://github.com/bowang-lab/MAESTER) for the base of the training code.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/) (Python 3.14, CUDA 12.8 builds of PyTorch):

```bash
uv sync
```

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
│   └── loaders.py            build_dataloader: picks one of the two from the config
├── engine/
│   ├── train.py              optimizer and train_one_epoch
│   └── inference.py          dense per-pixel embeddings for whole cubes
└── utils.py                  seeding, config and checkpoint helpers, positional embeddings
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

## Running a training

All settings come from a YAML config (default: `configs/default.yaml`). Checkpoints are written to `--logdir`.

Pick the GPUs with `--gpus` (ids as shown by `nvidia-smi`). One training process is started per GPU:

```bash
uv run python train.py --gpus 0                                  # single GPU
uv run python train.py --gpus 0,1,2 --logdir ./checkpoints/run1  # three GPUs
```

`batch_size` in the config is per GPU, so three GPUs train with three times the total batch size.
If `CUDA_VISIBLE_DEVICES` is already set (e.g. by a job scheduler), the ids passed to `--gpus` index into it.

### Arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `--gpus` | `0` | Comma-separated GPU ids, e.g. `0,1,2` |
| `--model_config_dir` | `./configs` | Folder with the config file |
| `--model_config_name` | `default.yaml` | Config file name |
| `--logdir` | `./checkpoints` | Where checkpoints are saved (created if missing) |
| `--port` | a free port | Port used by `torch.distributed` to connect the GPU processes |
| `--dist_backend` | `nccl` | `torch.distributed` backend |

### Main config options

| Key | Meaning |
| --- | --- |
| `DATASET.loader` | `"htc"` (default): streaming loader from [imsy-htc](https://github.com/IMSY-DKFZ/htc) that takes `patches_per_image` crops from every cube it reads. `"torch"`: plain PyTorch `DataLoader`, one crop per cube read |
| `DATASET.patches_per_image` | htc loader: crops per cube read. Higher is faster, but each batch then holds crops from fewer images |
| `DATASET.epoch_size` | htc loader: crops per GPU per epoch. Default: images per GPU × `patches_per_image` |
| `DATASET.subjects` | Train on some pigs only, e.g. `["P086", "P087"]`; `null` for all 11 |
| `DATASET.batch_size`, `DATASET.num_workers` | Per GPU. With the htc loader, `batch_size` must be divisible by `num_workers` |
| `DATASET.spatial_aug`, `DATASET.spectral_aug` | `true`/`false`: spatial (flips, 90° rotations) and spectral (intensity, per-band gain, noise) augmentation, independent of each other |
| `ENGINE.epoch` | Number of epochs |
| `MODEL.mask_ratio` | Fraction of patches that are masked |

### Output

- Rank 0 prints the mean training loss after every epoch.
- Every 50 epochs, the model weights are saved to `<logdir>/latest.pt`, overwriting the previous file.
  Only the weights are saved (no optimizer state), so a run cannot be resumed from it.

### Things to know

- **Loading speed.** Reading cubes is the bottleneck. From the network mount above, the htc loader reaches
  about 27 crops/s with L1 cubes (about 1 hour per epoch on one GPU), and raw cubes are slower still.
  Copy the data to a local disk for long runs.
- **Epoch count.** The default `ENGINE.epoch: 2800` comes from the original MAESTER setup and is far too
  many for this dataset at current loading speeds; set it for your run.
- **htc warnings.** htc prints `Could not find the environment variable PATH_HTC_RESULTS` once per process.
  It is harmless; set `PATH_HTC_RESULTS` to any folder to silence it.
