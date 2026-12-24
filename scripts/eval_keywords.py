"""Keyword baseline against the 200 labelled reviews.

    uv run python scripts/eval_keywords.py
"""

from collections import Counter

from sklearn.metrics import classification_report

from feedback_themes.data import load_labels, load_reviews
from feedback_themes.keywords import keyword_theme

labels = load_labels()
reviews = [r for r in load_reviews() if r.id in labels]
gold = [labels[r.id] for r in reviews]
pred = [keyword_theme(r.text) for r in reviews]
print(f"Keyword baseline on {len(reviews)} labelled reviews: accuracy {sum(g == p for g, p in zip(gold, pred)) / len(gold):.0%}")
print(classification_report(gold, pred, zero_division=0))
print("Most common confusions (gold -> predicted):")
for (g, p), n in Counter((g, p) for g, p in zip(gold, pred) if g != p).most_common(8):
    print(f"  {g} -> {p}: {n}")
