import math

import torch
from torch.nn import functional as F


def split(a, n):
    k, m = divmod(len(a), n)
    return (a[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(n))


@torch.no_grad()
def infer_embeddings(model, cube, cfg, device, batch_size=None):
    """
    Dense per-pixel embeddings for one hyperspectral cube.

    The cube is covered with sliding windows of the training size. From every window only the
    `central_patch` x `central_patch` tokens in the middle are kept (they have context on all sides),
    and each token is assigned to the pixel at the centre of its patch (index `patch_size // 2`
    inside the patch). Shifting the window grid by every pixel offset inside a patch gives one
    embedding per pixel. The border is zero-padded.

    Args:
        model: MAESTER model (not wrapped in DistributedDataParallel), already on `device`, in eval mode.
        cube: Tensor of shape (channels, height, width), preprocessed like the training data
            (see `HeiPorSpectralDataset.load_cube`).
        cfg: The full config (uses MODEL.img_size, MODEL.patch_size, MODEL.central_patch, DATASET.batch_size).
        device: Device to run the model on.
        batch_size: Number of windows per forward pass (default: 2 * DATASET.batch_size).

    Returns: CPU float tensor of shape (height, width, embed_dim).
    """
    vol_size = cfg["MODEL"]["img_size"]
    patch_size = cfg["MODEL"]["patch_size"]
    central_patch = cfg["MODEL"]["central_patch"]
    batch_size = batch_size or int(cfg["DATASET"]["batch_size"] * 2)

    side_patch_num = vol_size // patch_size
    first = (side_patch_num - central_patch) // 2  # index of the first central token along one side
    block = central_patch * patch_size  # pixels covered by the central tokens of one window
    assert 0 < central_patch <= side_patch_num, "central_patch must fit into the patch grid"

    _, height, width = cube.shape
    num_h, num_w = math.ceil(height / block), math.ceil(width / block)

    # Pad so that the window with origin (0, 0) has pixel (0, 0) at the centre of its first central
    # patch, and so that the last shifted window still fits.
    pad_before = first * patch_size + patch_size // 2
    extent_h = (patch_size - 1) + (num_h - 1) * block + vol_size
    extent_w = (patch_size - 1) + (num_w - 1) * block + vol_size
    padded = F.pad(
        cube,
        [pad_before, extent_w - pad_before - width, pad_before, extent_h - pad_before - height],
        "constant",
        0,
    ).to(device)

    # A window with origin (o_h, o_w) in the padded cube yields embeddings for the pixels
    # (o_h + r * patch_size, o_w + s * patch_size) with r, s in [0, central_patch)
    starts_h = torch.arange(patch_size)[:, None] + torch.arange(num_h)[None, :] * block
    starts_w = torch.arange(patch_size)[:, None] + torch.arange(num_w)[None, :] * block
    origins = torch.cartesian_prod(starts_h.flatten(), starts_w.flatten())
    token_offsets = torch.arange(central_patch) * patch_size

    # Slightly larger than the cube since the last windows may reach beyond it; cropped at the end
    out = None
    for batch in origins.split(batch_size):
        windows = torch.stack([padded[:, h : h + vol_size, w : w + vol_size] for h, w in batch.tolist()])
        rep = model.infer_latent(windows)[:, 1:, :]  # drop the cls token
        rep = rep.reshape(len(batch), side_patch_num, side_patch_num, -1)
        rep = rep[:, first : first + central_patch, first : first + central_patch]

        if out is None:
            out = torch.zeros(num_h * block + patch_size, num_w * block + patch_size, rep.shape[-1])
        index_h = (batch[:, 0, None] + token_offsets)[:, :, None]
        index_w = (batch[:, 1, None] + token_offsets)[:, None, :]
        out[index_h, index_w] = rep.float().cpu()

    return out[:height, :width]


def run_inference(rank, ngpus_per_node, scr, cfg, model, embedding_storage_path, device):
    """
    Computes per-pixel embeddings for a stack of cubes and writes them to a shared file.

    Args:
        rank: Index of this process; the cubes are split evenly across `ngpus_per_node` processes.
        ngpus_per_node: Number of processes sharing the work.
        scr: Tensor of shape (num_cubes, channels, height, width), preprocessed like the training data.
        cfg: The full config.
        model: MAESTER model on `device`.
        embedding_storage_path: File holding the float32 result of shape
            (num_cubes, height, width, embed_dim). Created if it does not exist.
        device: Device to run the model on.
    """
    num_cubes, _, height, width = scr.shape
    embed_dim = cfg["MODEL"]["embed_dim"]

    feature_storage = torch.from_file(
        embedding_storage_path,
        shared=True,
        size=num_cubes * height * width * embed_dim,
        dtype=torch.float32,
    ).reshape(num_cubes, height, width, embed_dim)

    model.eval()
    for i in list(split(range(num_cubes), ngpus_per_node))[rank]:
        feature_storage[i] = infer_embeddings(model, scr[i], cfg, device)

    print(f"Rank {rank}: Inference finished!")
