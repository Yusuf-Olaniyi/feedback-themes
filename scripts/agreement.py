"""Compare your 40 labels with the AI annotator's; save yours to labels/themes_human.csv.

    uv run python scripts/agreement.py
"""

import csv
from collections import Counter

from sklearn.metrics import cohen_kappa_score

from feedback_themes.data import LABELS, ROOT, load_labels
from feedback_themes.themes import THEMES

with open(ROOT / "data" / "annotate_40.csv", encoding="utf-8-sig", newline="") as f:
    rows = [r for r in csv.DictReader(f)]
mine = {r["id"]: r["theme"].strip().lower() for r in rows}
missing = [i for i, t in mine.items() if not t]
bad = {t for t in mine.values() if t and t not in THEMES}
if missing or bad:
    raise SystemExit(f"{len(missing)} rows have no theme; unknown themes: {bad or 'none'}")

with open(LABELS / "themes_human.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "theme"])
    w.writerows(sorted(mine.items()))

ai = load_labels()
ids = sorted(mine)
a, b = [mine[i] for i in ids], [ai[i] for i in ids]
agree = sum(x == y for x, y in zip(a, b))
print(f"Agreement: {agree}/{len(ids)}  Cohen's kappa {cohen_kappa_score(a, b):.2f}")
print("Disagreements (you -> AI):")
for (x, y), n in Counter((x, y) for x, y in zip(a, b) if x != y).most_common():
    print(f"  {x} -> {y}: {n}")
