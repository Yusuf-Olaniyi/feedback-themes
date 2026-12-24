"""Embeddings + clustering vs the keyword baseline, scored on the 200 labelled reviews.

    uv run python scripts/eval_clusters.py

All 1,905 reviews are clustered; the labels are used only to score the result. The first run
downloads the embedding model (about 130 MB) and embeds every review, about 1-3 minutes on a laptop.
"""

import json
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from feedback_themes.cluster import agreement, hdbscan, kmeans, pick_k, stability
from feedback_themes.data import ROOT, load_labels, load_reviews
from feedback_themes.embed import embed
from feedback_themes.keywords import keyword_theme
from feedback_themes.themes import THEMES

reviews = load_reviews()
labels = load_labels()
x = embed([r.text for r in reviews])
idx = [i for i, r in enumerate(reviews) if r.id in labels]
gold = [labels[reviews[i].id] for i in idx]
print(f"{len(reviews)} reviews embedded ({x.shape[1]} dimensions); {len(idx)} labelled\n")

results = []
kw = [keyword_theme(reviews[i].text) for i in idx]
results.append(("Keyword baseline", len(THEMES), agreement(kw, gold) | {"exact": np.mean([a == b for a, b in zip(kw, gold)])}))

best_k, sil = pick_k(x)
print("Silhouette by k: " + ", ".join(f"{k}: {s:.3f}" for k, s in sil.items()))
for name, k in [(f"k-means, k={len(THEMES)} (one per theme)", len(THEMES)), (f"k-means, k={best_k} (best silhouette)", best_k)]:
    c = kmeans(x, k)
    results.append((name, k, agreement([c[i] for i in idx], gold) | {"stability": stability(x, k)}))

h = hdbscan(x)
n_clusters, noise = len(set(h) - {-1}), float(np.mean(h == -1))
results.append((f"HDBSCAN, 384 dims ({noise:.0%} noise)", n_clusters, agreement([h[i] for i in idx], gold)))
# Density is hard to find in 384 dimensions (every point is far from every other), so retry on 10 PCA dimensions.
from sklearn.decomposition import PCA
x10 = PCA(10, random_state=0).fit_transform(x)
h = hdbscan(x10, min_cluster_size=10)
n_clusters, noise = len(set(h) - {-1}), float(np.mean(h == -1))
results.append((f"HDBSCAN, 10 PCA dims ({noise:.0%} noise)", n_clusters, agreement([h[i] for i in idx], gold)))

# For contrast: what the 200 labels buy if used to TRAIN a classifier instead of only to score.
clf = cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced"), x[idx], gold,
                        cv=StratifiedKFold(5, shuffle=True, random_state=0))
results.append(("Supervised: embeddings + logistic regression (5-fold CV)", len(THEMES),
                agreement(list(clf), gold) | {"exact": np.mean([a == b for a, b in zip(clf, gold)])}))

print(f"\n{'Method':58} {'groups':>6} {'ARI':>6} {'NMI':>6} {'majority acc':>12} {'stability':>9}")
for name, k, m in results:
    acc = m.get("exact", m["majority_accuracy"])
    st = f"{m['stability']:.2f}" if "stability" in m else "-"
    print(f"{name:58} {k:>6} {m['ari']:>6.2f} {m['nmi']:>6.2f} {acc:>12.0%} {st:>9}")
print("\n(For the keyword baseline and the classifier, 'majority acc' is plain accuracy; for clusters it names"
      " each cluster after its most common labelled theme, which flatters clustering.)")
print(f"Supervised macro F1: {f1_score(gold, clf, average='macro'):.2f}; "
      f"keyword macro F1: {f1_score(gold, kw, average='macro'):.2f}")

# Save the chosen clustering for naming and the digest.
c = kmeans(x, best_k)
out = ROOT / "data" / "clusters.json"
centroids = np.stack([x[c == k].mean(axis=0) for k in range(best_k)])
json.dump({"k": best_k, "assignments": {r.id: int(ci) for r, ci in zip(reviews, c)},
           "sizes": dict(Counter(map(int, c)))}, open(out, "w"))
np.save(ROOT / "data" / "centroids.npy", centroids)
print(f"\nSaved the k={best_k} clustering to {out}")
