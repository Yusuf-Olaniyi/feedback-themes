"""Write data/annotate_40.csv: 40 of the 200 labelled reviews, WITHOUT the AI's labels, for you
to label independently. Then run scripts/agreement.py.

    uv run python scripts/make_annotation_sheet.py
"""

import csv
import random

from feedback_themes.data import ROOT, load_labels, load_reviews

ids = sorted(load_labels())
chosen = set(random.Random(11).sample(ids, 40))
out = ROOT / "data" / "annotate_40.csv"
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "star", "text", "theme"])
    for r in load_reviews():
        if r.id in chosen:
            w.writerow([r.id, r.star, r.text, ""])
print(f"Wrote {out}. Fill the theme column using docs/themes.md, save, then run scripts/agreement.py")
