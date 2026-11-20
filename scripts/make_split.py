"""
Creates the train / test / unseen split file (see medical_mae/data/split.py). Run once; the file is meant
to be committed, so that every run uses the same images:

    uv run python -m scripts.make_split --root /path/to/HeiPorSPECTRAL --out splits/heiporspectral.json
"""

import argparse

from medical_mae.data.split import make_split, save_split


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="HeiPorSPECTRAL folder (containing data/)")
    parser.add_argument("--out", default="splits/heiporspectral.json")
    parser.add_argument("--n_unseen_subjects", type=int, default=2, help="pigs held out completely")
    parser.add_argument("--unseen_subjects", nargs="*", default=None, help="explicit pigs, e.g. P095 P096")
    parser.add_argument("--test_fraction", type=float, default=0.1, help="fraction of each pig's organ/situs groups")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    split = make_split(
        args.root,
        n_unseen_subjects=args.n_unseen_subjects,
        unseen_subjects=args.unseen_subjects,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    save_split(split, args.out)
    print(f"unseen subjects: {split['unseen_subjects']}")
    print(f"images: {split['n_images']} -> {args.out}")


if __name__ == "__main__":
    main()
