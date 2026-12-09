"""
Checks for medical_mae/segmentation_metrics.py (the label-based evaluation in scripts/visualisation/evaluation.ipynb).

Runs with pytest, or without it:  .venv/bin/python tests/test_metrics.py
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medical_mae.segmentation_metrics import (  # noqa: E402
    NOISE,
    OTHER,
    UNASSIGNED,
    ari_from_table,
    apply_mapping,
    assigned_only,
    chance_dice_per_class,
    check_disjoint,
    confusion,
    contingency,
    coverage,
    dice_per_class,
    fit_hdbscan,
    fit_mapping,
    fold_fit_sample,
    hcv_from_table,
    image_pixel_pool,
    lopo_folds,
    macro_dice,
    predict_hdbscan,
    predict_kmeans,
    vote,
)

ORGANS = np.array([0, 1, 2])


def toy():
    true = np.array([0, 0, 0, 1, 1, 2, 2])
    pred = np.array([0, 0, 1, 1, UNASSIGNED, 2, OTHER])
    return true, pred


def test_dice_known_answer():
    conf = confusion(*toy(), ORGANS)
    # organ 0: TP 2, FP 0, FN 1 -> 4/5; organ 1: TP 1, FP 1, FN 1 (UNASSIGNED) -> 2/4; organ 2: TP 1, FN 1 (OTHER) -> 2/3
    np.testing.assert_allclose(dice_per_class(conf), [0.8, 0.5, 2 / 3])
    np.testing.assert_allclose(macro_dice(conf), np.mean([0.8, 0.5, 2 / 3]))


def test_coverage_and_assigned_only():
    conf = confusion(*toy(), ORGANS)
    np.testing.assert_allclose(coverage(conf), 6 / 7)  # one UNASSIGNED pixel; OTHER is a prediction
    # without the UNASSIGNED pixel organ 1 has TP 1, FP 1, FN 0 -> 2/3
    np.testing.assert_allclose(dice_per_class(assigned_only(conf)), [0.8, 2 / 3, 2 / 3])
    np.testing.assert_allclose(coverage(assigned_only(conf)), 1.0)


def test_dice_absent_organ_is_nan():
    conf = confusion(np.array([0, 0]), np.array([0, 2]), ORGANS)
    d = dice_per_class(conf)
    assert np.isnan(d[1]) and np.isnan(d[2])  # not annotated: not part of the macro average
    np.testing.assert_allclose(macro_dice(conf), 2 / 3)  # organ 0: TP 1, FN 1


def test_mapping_many_to_one_unassigned_noise():
    clusters = np.array([0, 0, 0, 2, 2, 1, 1, 1, NOISE, NOISE, 4])
    true = np.array([5, 5, 7, 5, 5, 7, 7, 5, 3, 3, 9])
    mapping = fit_mapping(true, clusters, clusters=range(5))
    assert mapping[0] == 5 and mapping[2] == 5  # many-to-one
    assert mapping[1] == 7 and mapping[4] == 9
    assert mapping[3] == UNASSIGNED  # no annotated pixels
    assert mapping[NOISE] == UNASSIGNED  # noise never maps to an organ, even with a clear majority
    mapped = apply_mapping(mapping, np.array([0, 1, 2, 3, 4, NOISE, 6]))
    np.testing.assert_array_equal(mapped, [5, 7, 5, UNASSIGNED, 9, UNASSIGNED, UNASSIGNED])  # 6: never seen


def test_mapping_tie_goes_to_smallest_organ():
    assert fit_mapping(np.array([8, 2]), np.array([0, 0]))[0] == 2


def test_unassigned_counts_as_false_negative():
    conf = confusion(np.array([1, 1, 1, 1]), np.array([1, UNASSIGNED, UNASSIGNED, UNASSIGNED]), ORGANS)
    np.testing.assert_allclose(dice_per_class(conf)[1], 2 / 5)


def test_random_labels_ari_zero_and_chance_dice():
    rng = np.random.default_rng(0)
    n = 300_000
    true = rng.choice(6, n, p=[0.4, 0.25, 0.15, 0.1, 0.07, 0.03])
    raw = rng.integers(0, 12, n)  # clusters independent of the truth
    assert abs(adjusted_rand_score(true, raw)) < 0.002
    h, c, v = homogeneity_completeness_v_measure(true, raw)
    assert h < 0.002 and c < 0.002 and v < 0.002

    # random mapped predictions with fixed frequencies: macro Dice ~ the analytic chance level
    organs = np.arange(6)
    pred = rng.choice([0, 1, 2, 3, 4, 5, UNASSIGNED], n, p=[0.1, 0.3, 0.1, 0.1, 0.1, 0.1, 0.2])
    conf = confusion(true, pred, organs)
    np.testing.assert_allclose(macro_dice(conf), np.nanmean(chance_dice_per_class(conf)), atol=0.005)


def test_table_metrics_match_sklearn_and_ignore_permutation():
    rng = np.random.default_rng(1)
    true = rng.choice(5, 50_000)
    raw = np.where(rng.random(50_000) < 0.6, true * 2 + rng.integers(0, 2, 50_000), rng.integers(-1, 10, 50_000))
    _, _, table = contingency(true, raw)
    np.testing.assert_allclose(ari_from_table(table), adjusted_rand_score(true, raw), rtol=1e-12)
    np.testing.assert_allclose(hcv_from_table(table), homogeneity_completeness_v_measure(true, raw), rtol=1e-10)

    perm = rng.permutation(12) - 1  # relabel the raw ids -1..10
    relabelled = perm[raw + 1]
    np.testing.assert_allclose(adjusted_rand_score(true, relabelled), adjusted_rand_score(true, raw), rtol=1e-12)
    np.testing.assert_allclose(homogeneity_completeness_v_measure(true, relabelled),
                               homogeneity_completeness_v_measure(true, raw), rtol=1e-10)
    _, _, table2 = contingency(true, relabelled)
    np.testing.assert_allclose(ari_from_table(table2), ari_from_table(table), rtol=1e-12)


def test_table_metrics_degenerate():
    assert ari_from_table(np.array([[5]])) == 1.0  # one class, one cluster (sklearn convention)
    np.testing.assert_allclose(hcv_from_table(np.array([[5, 5]])), homogeneity_completeness_v_measure([0] * 10, [0] * 5 + [1] * 5))


def test_lopo_folds_disjoint():
    pigs = [f"P{i:03d}" for i in range(86, 97)]
    folds = lopo_folds(pigs + pigs[:3])  # duplicates are ignored
    assert len(folds) == 11
    for held_out, fit in folds:
        check_disjoint(held_out, fit)
        assert held_out not in fit and sorted(fit + [held_out]) == sorted(pigs)
    try:
        check_disjoint("P086", ["P086", "P087"])
    except AssertionError:
        pass
    else:
        raise AssertionError("check_disjoint accepted an overlapping fold")


def test_sampling_is_reproducible():
    a = image_pixel_pool("P086#x", 1000, 50, seed=0)
    assert np.array_equal(a, image_pixel_pool("P086#x", 1000, 50, seed=0))
    assert not np.array_equal(a, image_pixel_pool("P087#x", 1000, 50, seed=0))
    assert len(np.unique(a)) == 50
    s = fold_fit_sample([50, 50, 50], 100, seed=0)
    assert len(np.unique(s)) == 100 and s.max() < 150


def test_predict_kmeans_matches_sklearn():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(5_000, 16)).astype(np.float32)
    km = KMeans(7, n_init=2, random_state=0).fit(X)
    np.testing.assert_array_equal(predict_kmeans(km.cluster_centers_, X.astype(np.float16).astype(np.float32), batch=999),
                                  km.predict(X.astype(np.float16).astype(np.float32)))


def knn_problem():
    rng = np.random.default_rng(3)
    X_fit = rng.normal(size=(2_000, 8)).astype(np.float32)
    labels = np.where(X_fit[:, 0] > 0.8, -1, (X_fit[:, 1] > 0).astype(int) + 2 * (X_fit[:, 2] > 0)).astype(np.int16)
    X = np.concatenate([rng.normal(size=(3_000, 8)).astype(np.float32), X_fit[:50]])  # 50 exact duplicates
    return X_fit, labels, X


def test_vote_matches_sklearn_distance_weighting():
    from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

    X_fit, labels, X = knn_problem()
    distances, neighbours = NearestNeighbors(n_neighbors=15).fit(X_fit).kneighbors(X)
    expected = KNeighborsClassifier(15, weights="distance").fit(X_fit, labels).predict(X)
    np.testing.assert_array_equal(vote(distances, labels[neighbours], np.unique(labels)), expected)
    clf = KNeighborsClassifier(15, weights="distance").fit(X_fit, labels)
    _, shares = vote(distances, labels[neighbours], np.unique(labels), return_votes=True)
    np.testing.assert_allclose(shares, clf.predict_proba(X), rtol=1e-6, atol=1e-9)


def gpu_available():
    try:
        import cuml  # noqa: F401
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def test_hdbscan_on_gpu():
    """cuML HDBSCAN fits, and the GPU vote agrees with sklearn's KNeighborsClassifier (skipped without a GPU)."""
    if not gpu_available():
        print("    (skipped: no cuML / GPU)")
        return
    from sklearn.neighbors import KNeighborsClassifier

    X_fit, labels, X = knn_problem()
    expected = KNeighborsClassifier(15, weights="distance").fit(X_fit, labels).predict(X)
    agree = (predict_hdbscan(X_fit, labels, X, 15, batch=1_000) == expected).mean()
    assert agree > 0.999, agree  # float32 GPU distances can flip a near-tie
    blobs = np.concatenate([np.random.default_rng(i).normal(i * 10, 1, size=(500, 8)) for i in range(3)])
    fitted = fit_hdbscan(blobs, min_cluster_size=50, min_samples=10)
    assert len(fitted) == 1_500 and len(np.unique(fitted[fitted >= 0])) == 3


if __name__ == "__main__":
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
