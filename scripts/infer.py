"""
Computes dense per-pixel MAESTER embeddings for whole HeiPorSPECTRAL cubes with a trained checkpoint and
saves one file per image (<out_dir>/<image>.pt, a (height, width, embed_dim) tensor):

    uv run python -m scripts.infer --ckpt outputs/<run>/checkpoints/latest.pt --split test --out_dir embeddings/test

The images come from the split stored in the checkpoint (--split) or are listed explicitly (--images).

Scale: training cuts DATASET.crop_size crops and resizes them to DATASET.vol_size, so by default the cube is
upsampled by vol_size / crop_size before inference (the model sees tissue at the scale it was trained on), and
the embeddings are averaged back down to the cube's own resolution. --no_rescale turns this off.
"""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from medical_mae.data.dataset import HeiPorSpectralDataset
from medical_mae.engine import infer_embeddings
from medical_mae.models import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="checkpoint written by train.py")
    parser.add_argument("--out_dir", required=True, help="one <image>.pt per image is written here")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--split", help="split stored in the checkpoint: train, test or unseen")
    which.add_argument("--images", nargs="+", help="explicit images, e.g. P086#2021_04_15_10_22_48")
    parser.add_argument("--max_images", type=int, default=None, help="only the first N images")
    parser.add_argument("--root", default=None, help="HeiPorSPECTRAL folder, overrides the checkpoint's DATASET.root")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=None, help="windows per forward pass (default 2 * DATASET.batch_size)")
    parser.add_argument("--no_rescale", action="store_true", help="run at the cube's own resolution")
    parser.add_argument("--fp32", action="store_true", help="save float32 instead of float16")
    parser.add_argument("--overwrite", action="store_true", help="recompute images whose file already exists")
    args = parser.parse_args()

    # weights_only=False: the checkpoint also holds the config and split (plain python objects)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    data_cfg = dict(cfg["DATASET"])
    if args.root:
        data_cfg["root"] = args.root

    if args.split:
        if not ckpt.get("split") or args.split not in ckpt["split"]:
            raise SystemExit(f"Checkpoint has no split {args.split!r}; use --images instead")
        images = ckpt["split"][args.split]
    else:
        images = args.images
    images = images[: args.max_images]

    device = torch.device(args.device)
    model = build_model(cfg["MODEL"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    scale = 1.0 if args.no_rescale else data_cfg["vol_size"] / (data_cfg.get("crop_size") or data_cfg["vol_size"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"checkpoint epoch {ckpt['epoch']}, {len(images)} images, rescale x{scale:g} -> {out_dir}")

    for i, name in enumerate(images, 1):
        out_path = out_dir / f"{name}.pt"
        if out_path.exists() and not args.overwrite:
            print(f"[{i}/{len(images)}] {name}: exists, skipped")
            continue

        cube = HeiPorSpectralDataset(data_cfg, images=[name]).load_cube(0)  # (channels, height, width)
        height, width = cube.shape[1:]
        if scale != 1.0:
            # same interpolation as the training crops
            cube = F.interpolate(cube[None], scale_factor=scale, mode="bilinear", align_corners=False)[0]

        emb = infer_embeddings(model, cube, cfg, device, batch_size=args.batch_size)  # (h, w, embed_dim)
        if scale != 1.0:
            emb = F.interpolate(emb.permute(2, 0, 1)[None], size=(height, width), mode="area")[0].permute(1, 2, 0)

        emb = emb.contiguous() if args.fp32 else emb.half().contiguous()
        torch.save(emb, out_path)
        print(f"[{i}/{len(images)}] {name}: {tuple(emb.shape)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
