import numpy as np

from feedback_themes.cluster import agreement, kmeans, pick_k, stability


def blobs():
    rng = np.random.default_rng(0)
    centres = np.eye(3) * 5
    x = np.vstack([c + rng.normal(0, 0.3, (30, 3)) for c in centres])
    return x / np.linalg.norm(x, axis=1, keepdims=True), ["a"] * 30 + ["b"] * 30 + ["c"] * 30


def test_clear_clusters_are_found_and_stable():
    x, gold = blobs()
    k, _ = pick_k(x, ks=range(2, 6))
    assert k == 3
    m = agreement(list(kmeans(x, 3)), gold)
    assert m["ari"] > 0.95 and m["majority_accuracy"] == 1.0
    assert stability(x, 3) > 0.95


def test_agreement_ignores_cluster_numbering():
    gold = ["a", "a", "b", "b"]
    assert agreement([7, 7, 3, 3], gold)["ari"] == 1.0
