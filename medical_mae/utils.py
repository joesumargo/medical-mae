import os
import random

import numpy as np
import torch
import yaml


def set_deterministic(seed=42):
    """Seeds python, numpy and torch (all devices)."""
    torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def _deep_merge(base: dict, override: dict) -> dict:
    """`override` on top of `base`: nested dicts are merged key by key, any other value replaces the base value."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def read_yaml(path, _seen=()) -> dict:
    """
    Read a yaml config. A top-level `_base_: <file>` (relative to this file's folder) loads that config first and
    applies this file's settings on top of it, so a variant only lists what differs. Bases can have bases themselves.
    """
    path = os.path.realpath(path)
    if path in _seen:
        raise ValueError(f"Config inheritance cycle: {' -> '.join(_seen + (path,))}")
    with open(path, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file) or {}
    base = cfg.pop("_base_", None)
    if base is None:
        return cfg
    return _deep_merge(read_yaml(os.path.join(os.path.dirname(path), base), _seen + (path,)), cfg)


def save_checkpoint(path, state_dict, name):
    filename = os.path.join(path, name)
    torch.save(state_dict, filename)
    print("Saving checkpoint:", filename)


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    code is adopted from https://github.com/facebookresearch/mae
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed

