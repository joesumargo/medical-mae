"""
Train / test / unseen split of HeiPorSPECTRAL.

- unseen: every image of a few held-out pigs (subjects). Measures generalisation to new animals.
- test:   images of the training pigs that are never trained on. Images are held out as whole recording
          groups (subject, organ, situs): the camera takes several images of the same scene a few seconds
          apart (repetitions, angles), and putting near-duplicates of a training image into the test set
          would make the test loss meaningless. The groups are drawn per pig, so every training pig is
          represented in the test set.
- train:  everything else.

The split is created once with `scripts/make_split.py` and stored as JSON (image names such as
"P086#2021_04_15_09_22_02"), so that training, evaluation and downstream work all use the same images.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "test", "unseen")


def make_split(root, n_unseen_subjects=2, unseen_subjects=None, test_fraction=0.1, seed=0):
    """
    Builds the split from the dataset's annotation metadata (organ and situs of every image).

    Args:
        root: HeiPorSPECTRAL folder (the one containing `data/`).
        n_unseen_subjects: Number of pigs drawn (with `seed`) for the unseen split, if `unseen_subjects` is None.
        unseen_subjects: Explicit list of held-out pigs, e.g. ["P095", "P096"].
        test_fraction: Fraction of the (subject, organ, situs) groups of each training pig used for testing.
        seed: Seed for drawing the unseen pigs and the test groups.

    Returns: dict with the image names per split plus the settings that produced it.
    """
    import os

    root = Path(root).resolve()
    os.environ.setdefault("PATH_Tivita_HeiPorSPECTRAL", str(root))
    from htc.tivita.DataPath import DataPath

    groups = defaultdict(list)  # (subject, organ, situs) -> image names
    for path in DataPath.iterate(root / "data"):
        label_meta = path.meta("label_meta") or {}
        if label_meta:
            organ = next(iter(label_meta))  # first annotated organ (2 images carry two)
            key = (path.subject_name, organ, str(label_meta[organ].get("situs")))
        else:  # no annotation metadata: the image is its own group
            key = (path.subject_name, path.image_name(), "")
        groups[key].append(path.image_name())

    rng = random.Random(seed)
    subjects = sorted({key[0] for key in groups})
    if unseen_subjects is None:
        unseen_subjects = sorted(rng.sample(subjects, n_unseen_subjects))
    unknown = set(unseen_subjects) - set(subjects)
    if unknown:
        raise ValueError(f"Unknown subjects {sorted(unknown)}, available: {subjects}")

    split = {name: [] for name in SPLITS}
    for subject in subjects:
        keys = sorted(k for k in groups if k[0] == subject)
        if subject in unseen_subjects:
            split["unseen"] += [name for k in keys for name in groups[k]]
            continue
        test_keys = set(rng.sample(keys, round(len(keys) * test_fraction)))
        for k in keys:
            split["test" if k in test_keys else "train"] += groups[k]

    return {
        "dataset": "HeiPorSPECTRAL",
        "group_by": ["subject", "organ", "situs"],
        "seed": seed,
        "test_fraction": test_fraction,
        "unseen_subjects": sorted(unseen_subjects),
        "n_images": {name: len(split[name]) for name in SPLITS},
        **{name: sorted(split[name]) for name in SPLITS},
    }


def save_split(split, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=1)


def load_split(path):
    """Reads a split file and checks that no image appears in two splits."""
    with open(path, "r", encoding="utf-8") as f:
        split = json.load(f)
    seen = {}
    for name in SPLITS:
        for image in split[name]:
            if image in seen:
                raise ValueError(f"{path}: image {image} is in both {seen[image]!r} and {name!r}")
            seen[image] = name
    return split


def cube_path(root, source, image_name, l1_dir=None):
    """
    File of the cube for an image name such as "P086#2021_04_15_09_22_02".
    l1_dir: folder holding the L1 .blosc files (e.g. a copy on local disk, see scripts/cache_l1.sh);
    default <root>/intermediates/preprocessing/L1.
    """
    root = Path(root)
    if source == "L1":
        return Path(l1_dir or root / "intermediates" / "preprocessing" / "L1") / f"{image_name}.blosc"
    if source == "raw":
        subject, timestamp = image_name.split("#")
        return root / "data" / "subjects" / subject / timestamp / f"{timestamp}_SpecCube.dat"
    raise ValueError(f"Unknown source {source!r}, expected 'L1' or 'raw'")


def image_name_of(path, source):
    """Inverse of `cube_path`."""
    path = Path(path)
    return path.stem if source == "L1" else f"{path.parent.parent.name}#{path.parent.name}"
