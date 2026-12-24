"""Clustering the review embeddings, and scoring clusters against the labelled themes."""

from collections import Counter

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


def kmeans(x: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)


def hdbscan(x: np.ndarray, min_cluster_size: int = 15) -> np.ndarray:
    """Density-based: finds its own number of clusters and marks outliers as -1 (noise)."""
    return HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean", copy=True).fit_predict(x)


def pick_k(x: np.ndarray, ks=range(5, 15), seed: int = 0) -> tuple[int, dict[int, float]]:
    """The k with the best silhouette score: how much closer points are to their own cluster than to the next."""
    scores = {k: float(silhouette_score(x, kmeans(x, k, seed), metric="cosine")) for k in ks}
    return max(scores, key=scores.get), scores


def agreement(clusters: list[int], gold: list[str]) -> dict[str, float]:
    """How well clusters line up with the labelled themes (labels are only used for scoring).

    ARI and NMI ignore cluster names. "Majority accuracy" names each cluster after its most common
    labelled theme and counts how many labelled reviews then get the right theme; it is optimistic,
    because the names are chosen by looking at the labels.
    """
    majority = {c: Counter(g for cc, g in zip(clusters, gold) if cc == c).most_common(1)[0][0] for c in set(clusters)}
    correct = sum(majority[c] == g for c, g in zip(clusters, gold))
    return {"ari": adjusted_rand_score(gold, clusters), "nmi": normalized_mutual_info_score(gold, clusters),
            "majority_accuracy": correct / len(gold)}


def stability(x: np.ndarray, k: int, seeds=range(5)) -> float:
    """Mean ARI between k-means runs with different seeds: 1.0 means the same clusters every time."""
    runs = [kmeans(x, k, s) for s in seeds]
    pairs = [(a, b) for i, a in enumerate(runs) for b in runs[i + 1:]]
    return float(np.mean([adjusted_rand_score(a, b) for a, b in pairs]))
