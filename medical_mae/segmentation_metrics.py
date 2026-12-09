"""
Label-based evaluation of an organ segmentation at annotated pixels, used by
scripts/visualisation/evaluation.ipynb (protocol: docs/evaluation_methodology.md).

Unsupervised methods (k-means, HDBSCAN) are fitted once per leave-one-pig-out fold on pixels of the *fit* pigs,
their clusters are mapped to organs with the fit pigs' annotations (many-to-one majority vote), and the frozen
model + mapping are applied to the held-out pig. Every metric is computed only on annotated pixels.

Label conventions
- Organs are the dataset's label indices (>= 0).
- Raw cluster ids are >= 0; HDBSCAN noise is NOISE (-1).
- Mapped predictions are organ indices, UNASSIGNED (-1: a cluster or noise mapped to no organ) or OTHER (-2: a
  class outside the evaluated organs, e.g. htc's background).

Everything here is plain numpy / scikit-learn, except HDBSCAN, which runs on the GPU with cuML (imported only when
used). It can be tested outside the notebook (tests/test_metrics.py).
"""

import zlib

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import mutual_info_score

NOISE = -1  # raw cluster id of HDBSCAN noise
UNASSIGNED = -1  # mapped prediction: no organ (noise, or a cluster without annotated fit pixels)
OTHER = -2  # mapped prediction: a class that is none of the evaluated organs


# ---- folds and sampling ----------------------------------------------------------------------------------------


def lopo_folds(pigs):
    """[(held-out pig, [fit pigs])] for leave-one-pig-out over `pigs`, sorted."""
    pigs = sorted(set(pigs))
    return [(p, [q for q in pigs if q != p]) for p in pigs]


def check_disjoint(held_out_pigs, fit_pigs):
    """Raise if a held-out pig is also a fit pig (its labels would leak into the mapping)."""
    overlap = set(np.atleast_1d(held_out_pigs)) & set(np.atleast_1d(fit_pigs))
    if overlap:
        raise AssertionError(f"held-out pig(s) {sorted(overlap)} are also fit pigs")


def image_pixel_pool(name, n_pixels, size, seed):
    """`size` random pixel indices of image `name` (fixed per image and seed, independent of the other images)."""
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    return rng.choice(n_pixels, min(size, n_pixels), replace=False)


def fold_fit_sample(pool_sizes, size, seed):
    """
    Indices into the concatenated pixel pools of the fit images: `size` uniformly random pixels.
    pool_sizes: pool length of every fit image, in a fixed (sorted) image order. Every image has the same
    number of pixels and the same pool size, so this samples pixels uniformly from the fit pigs' images.
    """
    total = int(np.sum(pool_sizes))
    return np.random.default_rng(seed).choice(total, min(size, total), replace=False)


# ---- clustering ------------------------------------------------------------------------------------------------


def fit_kmeans(X, n_clusters, n_init, seed):
    """(n_clusters, D) float32 centroids."""
    km = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=seed).fit(X)
    return km.cluster_centers_.astype(np.float32)


def predict_kmeans(centroids, X, batch=500_000):
    """Nearest centroid of every row of X (any float dtype, can be a memmap), int16."""
    c = np.asarray(centroids, dtype=np.float32)
    c_sq = (c**2).sum(1)
    out = np.empty(len(X), dtype=np.int16)
    for start in range(0, len(X), batch):
        x = np.asarray(X[start : start + batch], dtype=np.float32)
        out[start : start + batch] = (c_sq - 2 * x @ c.T).argmin(1)  # ||x||^2 is the same for every centroid
    return out


def fit_hdbscan(X, min_cluster_size, min_samples):
    """HDBSCAN labels of X (noise = NOISE) with leaf cluster selection, on the GPU (cuML)."""
    import cuml
    from cuml.cluster.hdbscan import HDBSCAN as GpuHDBSCAN

    with cuml.using_output_type("numpy"):
        hdb = GpuHDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                         cluster_selection_method="leaf").fit(np.ascontiguousarray(X, dtype=np.float32))
        return np.asarray(hdb.labels_).astype(np.int16)


def vote(distances, neighbour_labels, classes, return_votes=False):
    """
    Distance-weighted vote of each row's neighbours, the rule of sklearn's KNeighborsClassifier(weights="distance"):
    weight 1 / distance, or, if a neighbour is at distance 0, only the neighbours at distance 0 count. Ties go to the
    first class in `classes` (sorted). Returns the winning class per row (and, with return_votes, every class's
    share of the vote, (rows, classes)).
    """
    exact = distances <= 1e-6  # float32 GPU distances of identical points are not exactly 0
    weights = np.where(exact.any(1, keepdims=True), exact, 1 / np.maximum(distances, 1e-6))
    codes = np.searchsorted(classes, neighbour_labels)
    rows = np.repeat(np.arange(len(distances)), distances.shape[1])
    votes = np.bincount(rows * len(classes) + codes.ravel(), weights=weights.ravel(),
                        minlength=len(distances) * len(classes)).reshape(len(distances), len(classes))
    winner = classes[votes.argmax(1)]
    return (winner, votes / votes.sum(1, keepdims=True)) if return_votes else winner


def predict_hdbscan(X_fit, labels, X, knn, batch=500_000, return_votes=False):
    """
    Label of every row of X (can be a memmap) by a distance-weighted vote of its `knn` nearest fitted points (noise is
    a label too), with the neighbours found on the GPU (cuML). Same rule as KNeighborsClassifier(weights="distance").
    return_votes: also (classes, vote shares (rows, classes)), like KNeighborsClassifier.predict_proba.
    """
    import cuml
    from cuml.neighbors import NearestNeighbors

    labels = np.asarray(labels)
    classes = np.unique(labels)
    out = np.empty(len(X), dtype=np.int16)
    shares = np.empty((len(X), len(classes)), dtype=np.float32) if return_votes else None
    with cuml.using_output_type("numpy"):
        nn = NearestNeighbors(n_neighbors=knn).fit(np.ascontiguousarray(X_fit, dtype=np.float32))
        for start in range(0, len(X), batch):
            distances, neighbours = nn.kneighbors(np.ascontiguousarray(X[start : start + batch], dtype=np.float32))
            result = vote(np.asarray(distances), labels[np.asarray(neighbours)], classes, return_votes)
            if return_votes:
                out[start : start + batch], shares[start : start + batch] = result
            else:
                out[start : start + batch] = result
    return (out, classes, shares) if return_votes else out


# ---- cluster -> organ mapping -----------------------------------------------------------------------------------


def contingency(a, b):
    """(unique a, unique b, table[i, j] = #pixels with a == a_i and b == b_j), int64."""
    a_ids, a_inv = np.unique(np.asarray(a), return_inverse=True)
    b_ids, b_inv = np.unique(np.asarray(b), return_inverse=True)
    table = np.bincount(a_inv.ravel() * len(b_ids) + b_inv.ravel(), minlength=len(a_ids) * len(b_ids))
    return a_ids, b_ids, table.reshape(len(a_ids), len(b_ids)).astype(np.int64)


def fit_mapping(true_organ, cluster_id, clusters=None):
    """
    {cluster: organ}: every cluster maps to the organ holding the majority of its annotated pixels (many-to-one;
    ties go to the smallest organ index). Noise maps to UNASSIGNED. Clusters listed in `clusters` without
    annotated pixels map to UNASSIGNED; clusters not seen at all are UNASSIGNED in apply_mapping too.
    """
    organs, ids, table = contingency(cluster_id, true_organ)  # rows: clusters, columns: organs
    mapping = {int(c): int(ids[row.argmax()]) for c, row in zip(organs, table)}
    for c in [] if clusters is None else clusters:
        mapping.setdefault(int(c), UNASSIGNED)
    mapping[NOISE] = UNASSIGNED
    return mapping


def apply_mapping(mapping, cluster_id):
    """Mapped organ of every pixel (int8); ids missing from `mapping` are UNASSIGNED."""
    cluster_id = np.asarray(cluster_id)
    out = np.full(cluster_id.shape, UNASSIGNED, dtype=np.int8)
    for c, organ in mapping.items():
        out[cluster_id == c] = organ
    return out


# ---- Dice and coverage from a confusion matrix -------------------------------------------------------------------


def confusion(true_organ, pred, organs):
    """
    (len(organs), len(organs) + 2) int64 counts: rows = true organ, columns = predicted organ, then OTHER, then
    UNASSIGNED. A prediction that is not in `organs` and not UNASSIGNED counts as OTHER.
    """
    organs = np.asarray(organs)
    if not np.all(np.diff(organs) > 0):
        raise ValueError("organs must be sorted and unique")
    n = len(organs)
    true_organ, pred = np.asarray(true_organ).ravel(), np.asarray(pred).ravel()
    true_idx = np.searchsorted(organs, true_organ)
    if not np.array_equal(organs[np.clip(true_idx, 0, n - 1)], true_organ):
        raise ValueError("a true organ is not in `organs`")
    pos = np.clip(np.searchsorted(organs, pred), 0, n - 1)
    pred_idx = np.where(organs[pos] == pred, pos, n)  # n = OTHER
    pred_idx[pred == UNASSIGNED] = n + 1
    counts = np.bincount(true_idx * (n + 2) + pred_idx, minlength=n * (n + 2))
    return counts.reshape(n, n + 2).astype(np.int64)


def dice_per_class(conf):
    """Dice of every organ (NaN if the organ has no annotated pixels). FN includes OTHER and UNASSIGNED pixels."""
    conf = np.asarray(conf, dtype=float)
    n = len(conf)
    tp = np.diag(conf[:, :n])
    fp = conf[:, :n].sum(0) - tp  # annotated as another organ, predicted this one
    fn = conf.sum(1) - tp  # this organ, predicted as anything else (incl. OTHER / UNASSIGNED)
    present = conf.sum(1) > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        dice = 2 * tp / (2 * tp + fp + fn)
    return np.where(present, dice, np.nan)


def macro_dice(conf):
    d = dice_per_class(conf)
    return float(np.nanmean(d)) if np.isfinite(d).any() else np.nan


def coverage(conf):
    """Share of annotated pixels whose prediction is not UNASSIGNED."""
    conf = np.asarray(conf)
    total = conf.sum()
    return float(1 - conf[:, -1].sum() / total) if total else np.nan


def assigned_only(conf):
    """The confusion matrix restricted to covered pixels (UNASSIGNED pixels dropped)."""
    conf = np.array(conf, copy=True)
    conf[:, -1] = 0
    return conf


def chance_dice_per_class(conf):
    """
    Expected Dice of every organ for a random assignment with the same predicted-class frequencies, independent of
    the truth: with p = organ share and q = share predicted as the organ, E[Dice] ~ 2pq / (p + q).
    """
    conf = np.asarray(conf, dtype=float)
    n = len(conf)
    total = conf.sum()
    p = conf.sum(1) / total
    q = conf[:, :n].sum(0) / total
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(p + q > 0, 2 * p * q / (p + q), 0.0)
    return np.where(p > 0, d, np.nan)


# ---- clustering-agreement metrics from a contingency table ----------------------------------------------------


def ari_from_table(table):
    """Adjusted Rand index from a (true x predicted) contingency table; equals sklearn's adjusted_rand_score."""
    table = np.asarray(table, dtype=np.int64)
    n = int(table.sum())
    sum_squares = int((table.astype(object) ** 2).sum())
    n_true = table.sum(1).astype(object)
    n_pred = table.sum(0).astype(object)
    tp = sum_squares - n
    fp = int((table.astype(object) @ n_pred).sum()) - sum_squares
    fn = int((table.T.astype(object) @ n_true).sum()) - sum_squares
    tn = n * n - fp - fn - sum_squares
    if fn == 0 and fp == 0:
        return 1.0
    return 2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))


def _entropy(counts):
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts > 0]
    if len(counts) <= 1:
        return 0.0
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def hcv_from_table(table):
    """(homogeneity, completeness, V-measure) from a (true x predicted) table; equals sklearn's."""
    table = np.asarray(table, dtype=np.int64)
    h_true, h_pred = _entropy(table.sum(1)), _entropy(table.sum(0))
    mi = mutual_info_score(None, None, contingency=table)
    homogeneity = mi / h_true if h_true else 1.0
    completeness = mi / h_pred if h_pred else 1.0
    v = 2 * homogeneity * completeness / (homogeneity + completeness) if homogeneity + completeness else 0.0
    return homogeneity, completeness, v


# ---- aggregation over pigs ----------------------------------------------------------------------------------------


def weighted_mean(values, weights):
    values, weights = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    keep = np.isfinite(values) & (weights > 0)
    return float((values[keep] * weights[keep]).sum() / weights[keep].sum()) if keep.any() else np.nan


def bootstrap_units(n_units, statistic, n_boot=2000, seed=0):
    """
    95% percentile interval of `statistic(multiplicity)` when the units (pigs) are resampled with replacement.
    `statistic` gets an int vector: how often each unit was drawn.
    """
    rng = np.random.default_rng(seed)
    values = np.array([statistic(np.bincount(rng.integers(0, n_units, n_units), minlength=n_units))
                       for _ in range(n_boot)])
    values = values[np.isfinite(values)]
    return tuple(np.percentile(values, [2.5, 97.5])) if len(values) else (np.nan, np.nan)
