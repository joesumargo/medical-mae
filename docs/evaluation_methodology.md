# Evaluation methodology

How the per-pixel MAESTER embeddings are evaluated on HeiPorSPECTRAL organ segmentation, and how they are
compared with a supervised U-Net. The analysis lives in
[scripts/visualisation/evaluation.ipynb](../scripts/visualisation/evaluation.ipynb).

## Question

Do the self-supervised embeddings separate the annotated organs, and does that differ between **pigs** and
between **organs**? As a supervised reference, the same organs are scored with a pretrained hyperspectral
segmentation U-Net.

## Data

- **Images**: HeiPorSPECTRAL L1-normalised cubes (480 × 640 pixels, 100 channels from 500 to 1000 nm).
- **Split** ([splits/heiporspectral.json](../splits/heiporspectral.json), see the README):
  - `test`: 477 images, i.e. 10% of the (pig, organ, situs) recording groups of the 9 training pigs. Whole
    groups are held out because the 9 recordings of one situs are near-duplicates.
  - `unseen`: 1008 images of 2 pigs (P092, P096) that are never trained on.
  - `train` (4271 images) is used only for pretraining and is not evaluated.
- **Annotations**: every image has a polygon annotation of (usually) one organ from several annotators
  (`intermediates/segmentations/<image>.blosc`, one label map per annotator).
- **Ground truth**: for each annotated organ, the **majority mask**, i.e. the pixels that at least half of the
  annotators assigned to the organ. Each (image, organ) pair is one evaluated *organ instance*.

## Embeddings

[scripts/infer.py](../scripts/infer.py) computes one embedding (192-d) per pixel with a trained checkpoint:

1. The cube is upsampled by `vol_size / crop_size` (240 / 80 = 3×), so the model sees tissue at the scale it was
   trained on.
2. Sliding windows of the training size (240 × 240) cover the cube. Only the central tokens of each window are
   kept, so every token has context on all sides. Shifting the window grid by every offset inside a 5 × 5 patch
   gives one embedding per pixel.
3. The embeddings are area-averaged back down to the cube's own resolution.

## Methods compared

### k-means on the embeddings (ours, unsupervised)

For every image separately:

1. Fit PCA (16 components) and then k-means (k = 8, 10 restarts) on 50 000 random pixels of the image's
   embeddings, and assign every pixel to its nearest centroid. No labels are involved in this step.
2. For each annotated organ, pick the cluster with the highest IoU against the ground truth as "the organ".

The annotation is used only for this matching step, i.e. to choose 1 of 8 clusters. The score therefore
measures whether the organ forms its own natural cluster in embedding space.

### k-means without PCA (ours, unsupervised)

Identical to the above (same 50 000 pixels, k, restarts and seed), except that step 1 skips PCA: k-means is fitted
on the full 192-d embedding. Comparing the two shows whether reducing to 16 components discards organ information,
or whether the extra dimensions mostly add noise to the distances.

### HDBSCAN (ours, unsupervised)

A density-based alternative to k-means. It picks the number of clusters itself, allows clusters of any shape and
leaves pixels outside dense regions unassigned (noise). For every image separately:

1. Use the same 16-d PCA features as k-means. Fit HDBSCAN on 20 000 of the 50 000 k-means pixels, with
   `min_cluster_size` = 100 pixels (0.5% of the fitted pixels), `min_samples` = 10 and **leaf** cluster
   selection.
2. HDBSCAN cannot label new points, so each of the image's pixels gets the label chosen by a distance-weighted
   vote of its 15 nearest fitted pixels. Noise is one of the labels.
3. For each annotated organ, pick the cluster with the highest IoU against the ground truth, as for k-means.
   Noise pixels are never part of the matched cluster.

Two choices were needed to make HDBSCAN usable here:

- **Leaf selection, not the default.** The default "excess of mass" selection keeps the most stable clusters. On
  these images that is almost always a single cluster covering about 98% of the image, which matches no organ.
  Leaf selection keeps the finest clusters of the hierarchy instead.
- **Fitting on a subsample.** Fitting on all ~300 000 pixels is too slow, and fitting on 50 000 took about 5 times
  as long as on 20 000.

The settings were chosen by comparing a few configurations on 12 test images. They are therefore tuned slightly
on the evaluation data, which k-means (with its fixed k = 8) is not.

### htc U-Net (supervised reference)

The pretrained image-level HSI model from [htc](https://github.com/IMSY-DKFZ/htc)
(`2022-02-03_22-58-44_generated_default_model_comparison`, 5-fold ensemble). It was trained with labels on
other pigs, not the ones evaluated here. It runs on the same L1 cube and outputs softmax probabilities over 18
organs plus background. Organs are matched to its classes by name. Organs outside its label set (bile fluid,
bone, cartilage) get no htc score, and neither does the one image for which it returned NaN.

The U-Net never sees the evaluation annotation, so its scores are genuine predictions.

### Method removed: in-image prototype

An earlier version also scored a "prototype": the cosine similarity of every pixel to the mean embedding of
the annotated pixels, with the IoU threshold chosen against the ground truth. It was dropped because it builds
its detector from the very pixels it is scored on, so it is an oracle and not a realistic method.

## Metrics

Every metric is computed per organ instance, against the majority mask.

| Metric | k-means (both variants) | HDBSCAN | htc U-Net |
| --- | --- | --- | --- |
| **IoU** (hard mask) | matched cluster vs. ground truth | matched cluster vs. ground truth | argmax prediction == organ class vs. ground truth |
| **AP** (per-pixel ranking, threshold-free) | score = −distance to the matched cluster's centroid | score = the matched cluster's share of the neighbour vote | score = softmax probability of the organ class |

- **Chance level for AP** is the organ's share of the image (about 0.05 on average), i.e. the AP of a random
  score.

## Analyses

1. **Data overview**: organ instances per pig and organ. Pigs contribute different organ mixes, which
   confounds raw per-pig comparisons.
2. **Overall**: mean and 95% bootstrap CI (2000 resamples over organ instances) of every metric. A second column
   restricts every method to the organs htc can score, for a like-for-like comparison.
3. **Pigs**: per-pig scores, plus **organ-adjusted** scores (score minus the mean score of that organ over all
   pigs) to remove the organ-mix effect. A Kruskal-Wallis test checks whether the pigs differ at all. Unseen
   pigs are marked.
4. **Organs**: per-organ scores, with a Kruskal-Wallis test across organs.
5. **Pig × organ**: heatmap of the mean AP for every combination, which shows whether an organ is equally well
   separated in every pig.
6. **Organ size**: Spearman correlation between the score and the organ's share of the image (small structures
   rarely form their own cluster, and a few boundary pixels cost them a lot of IoU).
7. **Cross-pig consistency**: the mean embedding of every organ instance is computed, the component shared by
   all of them is removed, and their cosine similarities are compared by pair type: same or different organ ×
   same or different pig. If the embeddings encode the organ rather than the animal, same-organ/other-pig pairs
   should be much more similar than other-organ/same-pig pairs. A classifier trained on some pigs needs this
   in order to transfer to new pigs.
8. **Hardest and easiest instances**, ranked by k-means AP.

## Reproducing

```bash
uv run python -m scripts.infer --ckpt outputs/<run>/checkpoints/latest.pt --split test   --out_dir embeddings/test
uv run python -m scripts.infer --ckpt outputs/<run>/checkpoints/latest.pt --split unseen --out_dir embeddings/unseen
```

Then run the notebook with the project environment (`.venv`, which provides `htc`). The k-means scores take
about 5 s per image and are cached in `scripts/visualisation/cache/`, keyed by embedding folder and k-means
settings. An image is recomputed only when its embedding file changes. k-means without PCA (about 13 s per
image, run on `N_JOBS` images in parallel), HDBSCAN (about 35 min for the 477 test images, also in parallel) and the htc
predictions have their own caches (`kmeans_full_*.pkl`, `hdbscan_*.pkl`, `htc_<run>.pkl`), so changing one method never invalidates another. Set `RECOMPUTE = True` to start over.

## Limitations

- **The comparison is not equal.** k-means and HDBSCAN get no organ labels and are fitted per image, whereas the
  U-Net was trained end-to-end on labelled pigs. The gap between them therefore mixes embedding quality with the absence
  of supervision. A like-for-like comparison would train a small head on the embeddings using the `train` pigs,
  e.g. a linear probe or nearest-mean classifier.
- **k-means scores depend on its settings.** An organ split across two clusters, or merged with its
  surroundings, scores poorly even if the embeddings separate it. The no-PCA variant covers the choice of
  dimensionality, but k (8) is fixed for every image regardless of how many structures it contains.
- **HDBSCAN has its own failure mode.** It leaves about half of each image's pixels as noise (median 49%), and
  noise never counts as the organ. That costs IoU on organs whose pixels are spread thinly in embedding space.
- **The U-Net does not cover every organ.** It has no class for 3 of the 19 annotated organs, so its means are
  over fewer instances (see the "htc organs only" column).
- **One organ per image, mostly.** Per-pig results depend on which organs each pig contributed, which section 3
  adjusts for only approximately.
