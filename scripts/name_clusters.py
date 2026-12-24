"""Ask the LLM to name the saved k-means clusters (1 request). Writes eval/cluster_names.md.

    uv run python scripts/name_clusters.py
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from feedback_themes.data import ROOT, load_labels, load_reviews
from feedback_themes.embed import embed
from feedback_themes.llm import chat_json
from feedback_themes.naming import ClusterNames, build_prompt, check_quotes, typical_reviews

saved = json.load(open(ROOT / "data" / "clusters.json"))
k = saved["k"]
reviews = load_reviews()
x = embed([r.text for r in reviews])
assign = np.array([saved["assignments"][r.id] for r in reviews])
sizes = {c: int((assign == c).sum()) for c in range(k)}
samples = typical_reviews(x, assign, [r.text for r in reviews], k)

raw = chat_json(build_prompt(samples, sizes), ClusterNames.model_json_schema(), "cluster_names")
names = ClusterNames.model_validate(raw)
quotes = check_quotes(names, samples)          # raises if any quote is not a real review in its cluster
print(f"All {sum(len(q) for q in quotes.values())} quotes are real reviews from their own cluster.\n")

labels = load_labels()
lines = ["# Clusters found by k-means, named by the LLM", "",
         f"k = {k}. Quotes are chosen by the model from each cluster's most typical reviews, by number, and checked.", "",
         "| Cluster | Name | Reviews | Most common labelled theme | Summary |", "|---|---|---|---|---|"]
for c in sorted(names.clusters, key=lambda c: -sizes[c.cluster]):
    labelled = Counter(labels[r.id] for r, a in zip(reviews, assign) if a == c.cluster and r.id in labels)
    top = ", ".join(f"{t} {n}" for t, n in labelled.most_common(2))
    lines.append(f"| {c.cluster} | {c.name} | {sizes[c.cluster]} | {top} | {c.summary} |")
    print(f"[{c.cluster}] {c.name} ({sizes[c.cluster]} reviews; labelled: {top})\n    {c.summary}")
    for q in quotes[c.cluster]:
        print(f'    "{q[:140]}"')
lines += ["", "## Quotes", ""]
for c in names.clusters:
    lines.append(f"**{c.name}**")
    lines += [f'- "{q[:200]}"' for q in quotes[c.cluster]] + [""]
out = ROOT / "eval" / "cluster_names.md"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(lines), encoding="utf-8")
print(f"\nWrote {out}")
