# Evaluation methodology

How the per-pixel MAESTER embeddings are evaluated on HeiPorSPECTRAL organ segmentation, and how they are
compared with a supervised U-Net. The analysis lives in
[scripts/visualisation/evaluation.ipynb](../scripts/visualisation/evaluation.ipynb). The protocol and metric
functions are in [medical_mae/segmentation_metrics.py](../medical_mae/segmentation_metrics.py) and are tested in
[tests/test_metrics.py](../tests/test_metrics.py).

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
  - `train` (4271 images) is used only for pretraining. It has no embeddings and is not evaluated.
- **Annotations**: every image has a polygon annotation of (usually) one organ from three annotators
  (`intermediates/segmentations/<image>.blosc`, one label map per annotator). Pixels outside the polygons are
  *unlabelled* (255), not "not the organ".
- **Annotated pixels**: a pixel is annotated if it is in the **majority mask** (at least half of the annotators) of
  exactly one organ. All metrics use annotated pixels only; every other pixel is ignored. Each (image, organ) pair
  with annotated pixels is one *organ instance*.

## Embeddings

[scripts/infer.py](../scripts/infer.py) computes one embedding (192-d) per pixel with a trained checkpoint:

1. The cube is upsampled by `vol_size / crop_size` (240 / 80 = 3×), so the model sees tissue at the scale it was
   trained on.
2. Sliding windows of the training size (240 × 240) cover the cube. Only the central tokens of each window are
   kept, so every token has context on all sides. Shifting the window grid by every offset inside a 5 × 5 patch
   gives one embedding per pixel.
3. The embeddings are area-averaged back down to the cube's own resolution.

## Why the protocol changed

The previous version clustered every image on its own. For each annotated organ it took the cluster with the
highest IoU against the annotation, then reported that cluster's IoU and AP. This had three problems:

- **Oracle choice.** The labels of the evaluated image picked the prediction, so the score measured the best case
  rather than what an unsupervised method would actually output.
- **Unstable for tiny organs.** For an organ of a few hundred pixels, a handful of pixels decided which cluster won.
- **Partial annotations scored as negatives.** Pixels outside the polygon are unlabelled, but IoU and AP counted
  them as "not the organ". A cluster that correctly covered more of the organ than the annotator drew was penalised
  for false positives.

The current protocol fixes the cluster → organ assignment **without seeing the evaluated pig's labels**, and scores
**annotated pixels only**. The old scores can still be reproduced with `LEGACY_METRICS = True` in the notebook. They
are no longer reported.

## Protocol

### Folds

**Leave-one-pig-out** over the 11 pigs that have embeddings: the 9 pretraining pigs (through their `test` images)
and the 2 unseen pigs. For each held-out pig, the other 10 are the *fit pigs*. Every pig is scored once, by the fold
that held it out. The notebook asserts that no fold's mapping uses pixels of its held-out pig.

### Methods

**k-means (ours, unsupervised).** For each fold:

1. Draw `GLOBAL_FIT_PIXELS` = 500 000 pixels uniformly at random (fixed seed) from **all** pixels of the fit pigs'
   images, annotated or not. In practice every image contributes a fixed random pool of 1000 pixels, and the
   fold samples from its fit images' pools. All images have the same size, so this is uniform over pixels.
2. Fit one k-means (10 restarts) on the full 192-d embedding.
3. Assign every annotated pixel to its nearest centroid.

The headline uses **k = 20**, the number of annotated organ classes. It was fixed before any result was seen and is
not tuned on labels. Because one clustering now has to cover ~20 organs across 10 pigs, k matters. k = 8, 16, 24
and 32 are therefore also run, and reported as a curve.

**HDBSCAN (ours, unsupervised).** Runs on the GPU with [cuML](https://docs.rapids.ai/api/cuml/stable/). For each
fold it is fitted on the first 20 000 of the fold's k-means pixels with the settings of the old per-image protocol:
`min_cluster_size` = 100, `min_samples` = 10, **leaf** selection. HDBSCAN cannot label new points, so every annotated
pixel gets the label of a distance-weighted vote of its 15 nearest fitted pixels. The neighbours are found on the
GPU (cuML `NearestNeighbors`), with the same weighting rule as scikit-learn's
`KNeighborsClassifier(weights="distance")`; a test checks that the two agree. Noise (-1) is one of the labels. On
the CPU (scikit-learn) this vote over ~23 M annotated pixels took ~45 min per fold; on the GPU it takes minutes.

These settings were tuned per image. Fitted on a sample that spans 10 pigs, the same density threshold leaves
most pixels as noise (about 86% in a probe before the run). This shows up as low coverage. The settings were
deliberately **not** retuned. Any retuning should use a label-free criterion.

**htc U-Net (supervised reference).** The pretrained image-level HSI model from
[htc](https://github.com/IMSY-DKFZ/htc) (`2022-02-03_22-58-44_generated_default_model_comparison`, 5-fold
ensemble), trained with labels on other pigs. It runs on the L1 cube, and its **argmax class** is the prediction,
matched to the organs by name. It needs no folds and no mapping. Classes that are not one of the evaluated organs
(e.g. background) count as a wrong prediction. The organs it has no class for (bile fluid, bone, cartilage) are
left out of its metrics. On a few images (6 of 1485) htc's GPU inference returns NaN for every pixel although
the input is finite; those images are rerun on the CPU, which gives finite output. An image whose CPU output were
not finite either would be left out.

### Cluster → organ mapping

For each fold, on the **fit pigs' annotated pixels only**:

- Each cluster maps to the organ that holds the majority of its annotated pixels. Several clusters may map to the
  same organ (many-to-one). Ties go to the smallest organ index.
- A cluster with no annotated fit-pig pixels maps to **unassigned**. So does HDBSCAN noise, always.

The mapping is then frozen and applied to the held-out pig's annotated pixels. The fold's model and mapping are
cached together with the held-out pig's per-image arrays of (true organ, raw cluster id, mapped organ).

## Metrics

All metrics are computed on annotated pixels, from counts **pooled over all images of the evaluated pigs**.
Per-image scores are never averaged. Every metric is reported for all 11 pigs (LOPO) and for the 2 unseen pigs on
their own. Each is also reported restricted to htc's organs, for a like-for-like comparison with the U-Net (that
variant would also drop, for every method, any image htc failed on even on the CPU; normally there are none).

1. **Macro Dice (headline).** For each organ c, Dice_c = 2TP / (2TP + FP + FN) from the pooled counts:
   - FP: pixels annotated as another organ but predicted as c.
   - FN: pixels of c predicted as anything else, **including unassigned**.

   Macro Dice is the mean over the organs present. A per-organ Dice table (with annotated pixel counts, pigs and
   instances per organ) is also given.
2. **Adjusted Rand index**: agreement of the **raw** cluster ids with the organs, with no mapping. Noise is its own
   label, and for htc the raw id is its class.
3. **Homogeneity / completeness / V-measure** on the same inputs. Homogeneity is high when every cluster holds a
   single organ; completeness is high when every organ falls into a single cluster. Over-clustering raises
   homogeneity and lowers completeness.
4. **Coverage**: the share of annotated pixels whose prediction is not unassigned (1.0 for htc). **Assigned-only
   macro Dice** is the macro Dice computed on the covered pixels only. It separates "wrong organ" from "no organ".

**Pooling ARI and H/C/V across folds.** Raw cluster ids from different folds come from different clusterings:
cluster 3 of one fold has nothing to do with cluster 3 of another. These metrics are therefore computed on each
held-out pig's own pixels, then averaged with the pig's annotated pixel count as the weight. Concatenating all pigs
with fold-specific ids would count every organ that occurs in several pigs as "split", which would lower
completeness and ARI for the clusterings but not for htc. htc is scored the same per-pig way. The values come from
contingency tables, and the notebook checks that they equal sklearn's `adjusted_rand_score` and
`homogeneity_completeness_v_measure`. No subsampling is needed.

**Chance levels.**
- Macro Dice: a random assignment with the same predicted-class frequencies, which has expected per-organ Dice
  2pq / (p + q) (p = organ share, q = share predicted as the organ).
- ARI and V-measure: the values after randomly permuting each pig's cluster ids (≈ 0).

**Uncertainty.** 95% confidence intervals for macro Dice, ARI and coverage come from bootstrapping over **pigs**:
2000 resamples of the pigs with replacement, each recomputed from the pooled counts. With 11 pigs these intervals
are rough. For the 2 unseen pigs they only show the range between the two. A per-pig table of every metric is given
as well.

## Analyses

1. **Data overview**: organ instances per pig and organ. Pigs contribute different organ mixes, which
   confounds raw per-pig comparisons.
2. **Overall** (section 3 of the notebook):
   - the summary table (one row per method; all pigs and unseen pigs; all organs and htc organs only; chance
     columns);
   - the per-organ Dice table;
   - the k-means curve over k;
   - the per-pig table.
3. **Pigs**: per-instance **recall** under the frozen mapping (the share of an instance's annotated pixels
   predicted as its organ), per pig. Also **organ-adjusted** recall (recall minus the mean recall of that organ over
   all pigs) to remove the organ-mix effect. A Kruskal-Wallis test checks whether the pigs differ at all. Unseen
   pigs are marked.
4. **Organs**: per-instance recall per organ, with a Kruskal-Wallis test, next to the pooled per-organ Dice and
   its chance level.
5. **Pig × organ**: heatmap of the mean recall for every combination.
6. **Organ size**: recall against the organ's share of the image (Spearman correlation).
7. **Cross-pig consistency**: the mean embedding of every organ instance is computed, the component shared by
   all of them is removed, and their cosine similarities are compared by pair type: same or different organ ×
   same or different pig. If the embeddings encode the organ rather than the animal, same-organ/other-pig pairs
   should be much more similar than other-organ/same-pig pairs.
8. **Hardest and easiest instances**, ranked by k-means recall.
9. **Example maps** (qualitative): full-image predictions of the fold that held out the image's pig. The outline
   is the union of all clusters mapped to the annotated organ.

## Reproducing

```bash
uv run python -m scripts.infer --ckpt outputs/<run>/checkpoints/latest.pt --split test   --out_dir embeddings/test
uv run python -m scripts.infer --ckpt outputs/<run>/checkpoints/latest.pt --split unseen --out_dir embeddings/unseen
.venv/bin/python tests/test_metrics.py   # unit tests of the metric functions (also run inside the notebook)
```

Then run the notebook with the project environment (`.venv`, which provides `htc` and cuML), on a machine with a
GPU: choose a free one with `CUDA_VISIBLE_DEVICES` before starting the kernel (HDBSCAN and htc use it). Or run
[scripts/run_evaluation.sh](../scripts/run_evaluation.sh) to do everything unattended. Everything is cached in
`scripts/visualisation/cache/`:

- `pixels/`: the annotated pixels' embeddings and a random pixel pool of every image, keyed by the embedding file's
  mtime, plus one consolidated, memory-mapped array of all of them (~10 GB). Building it reads every embedding once.
- `lopo/<method and settings>/<pig>.pkl`: one file per fold, method and setting. A fold is recomputed only when an
  embedding changes. Since every pig is a fit pig of some fold, any changed embedding recomputes all folds.
- `htc_<run>.pkl`: htc's argmax at the annotated pixels (plus its old per-organ IoU / AP).

Set `RECOMPUTE = True` to start over.

## Limitations

- **The comparison is not equal.** k-means and HDBSCAN get no labels for the clustering, and the fit pigs' labels
  only name the clusters. The U-Net was trained end-to-end with labels. The gap therefore mixes embedding quality
  with the absence of supervision. A closer comparison would train a small head on the embeddings using the fit
  pigs (e.g. a linear probe or a nearest-mean classifier) under the same folds.
- **k-means depends on k.** With a many-to-one mapping, more clusters reach more organs, so Dice tends to rise
  with k while completeness falls. The headline k = 20 was fixed in advance. The curve over k shows how much
  depends on it.
- **HDBSCAN is run with settings tuned for single images.** Globally, they leave most pixels as noise. Its
  coverage and assigned-only Dice show how much of its score that costs.
- **The U-Net does not cover every organ.** It has no class for 3 of the annotated organs, so its numbers are
  over fewer organs (compare the "htc organs only" rows).
- **Few pigs.** Bootstrap intervals over 11 pigs (or 2 unseen) are rough. Per-pig results also depend on which
  organs each pig contributed.
- **Annotated pixels only.** Ignoring unlabelled pixels avoids penalising predictions the annotators did not
  label, but it also means errors outside the polygons (e.g. an organ predicted where there is none) are never
  counted.
