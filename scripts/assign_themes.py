"""Train the theme classifier on the 200 labelled reviews and label every review. No API calls.

    uv run python scripts/assign_themes.py

Writes labels/predicted_themes.csv (review id -> theme; no review text), which the weekly digest
uses, so the scheduled job needs no model, no embeddings and no API key.
"""

import csv

from sklearn.linear_model import LogisticRegression

from feedback_themes.data import LABELS, load_labels, load_reviews
from feedback_themes.embed import embed

reviews = load_reviews()
labels = load_labels()
x = embed([r.text for r in reviews])
train = [i for i, r in enumerate(reviews) if r.id in labels]
clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(x[train], [labels[reviews[i].id] for i in train])
pred = clf.predict(x)
# Labelled reviews keep their human/AI label rather than the classifier's guess.
themes = {r.id: labels.get(r.id, p) for r, p in zip(reviews, pred)}
with open(LABELS / "predicted_themes.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "theme"])
    w.writerows(sorted(themes.items()))
from collections import Counter
print(f"Labelled {len(themes)} reviews: " + ", ".join(f"{t} {n}" for t, n in Counter(themes.values()).most_common()))
