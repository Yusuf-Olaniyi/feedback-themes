# feedback-themes

What are customers complaining about this week? This project turns raw app reviews into themes, and posts a weekly Slack digest of which problems are rising, quoted in customers' own words.

Data: 1,905 Google Play reviews (8+ words) of the **WordPress Android app**, April 2016 to April 2017, from the *Android Apps and User Feedback* dataset (Grano et al., 2017). The dataset has no stated licence, so **this repo does not redistribute the reviews**: it stores review ids and labels, plus a few short quotes in the results. `scripts/get_data.py` downloads the reviews from the dataset's own repository.

## Results (200 labelled reviews, 8 themes)

| Method | ARI | NMI | Accuracy | Stability across seeds |
|---|---|---|---|---|
| Keyword lists | 0.34 | 0.44 | 61% (macro F1 0.58) | – |
| Embeddings + k-means, k = 8 (one per theme) | 0.33 | 0.46 | 60%* | 0.93 |
| Embeddings + k-means, k = 7 (best silhouette) | 0.37 | 0.49 | 62%* | 0.89 |
| Embeddings + HDBSCAN, 384 dimensions | 0.00 | 0.00 | – (every review marked noise) | – |
| Embeddings + HDBSCAN, 10 PCA dimensions | –0.01 | 0.15 | – (86% noise) | – |
| **Embeddings + logistic regression on the 200 labels** (5-fold CV) | **0.57** | **0.56** | **72% (macro F1 0.64)** | – |

\* Clusters have no names, so each is named after its most common labelled theme; this flatters clustering.

Embeddings: `BAAI/bge-small-en-v1.5` via fastembed, run locally (no API calls). All 1,905 reviews are clustered; the labels are used only to score.

### How reliable are the labels?

The 200 labels were made by an AI annotator (Claude) following [docs/themes.md](docs/themes.md). A human then labelled 40 of them **blind**, without seeing the AI's labels ([scripts/agreement.py](scripts/agreement.py); raw labels in `labels/themes_human.csv`):

| | Result |
|---|---|
| Human and AI agree | 22 of 40 (55%) |
| Cohen's kappa | 0.47 (moderate) |

Where they disagreed:
- **Mixed reviews** ("good app, but it crashes sometimes"): the human usually chose praise, the AI the problem or request, as the guide says. This was the largest group, so the one-theme-per-review rule is the weak point; real feedback needs several themes per review.
- **`other` vs a specific area:** for general complaints ("very slow… can't find people to follow") the human chose `other` 7 times where the AI chose a specific area.

This changes how to read the results: **the classifier's 72% is agreement with the AI's labels, and a person agrees with those labels only about 55% of the time,** so the classifier has partly learned the AI annotator's style. Judged by a person, every method above would probably score lower. The ranking (classifier > clustering ≈ keywords) is measured on the same labels for all methods, so it is the more trustworthy finding.

What this shows:
- **Clustering matched hand-written keyword rules with no rules at all,** and gave nearly the same clusters on every run (stability 0.89 to 0.93).
- **Labelling 200 reviews and training a classifier beat both** (72% vs 61%). So the design uses each for what it is good at: clustering to *discover* themes, the classifier to *track* known themes week to week.
- **HDBSCAN found nothing.** In 384 dimensions every review is about equally far from every other, so there are no dense regions; even on 10 PCA dimensions 86% stayed noise. Review themes overlap too much ("great app but it crashes") for density-based clustering to separate.
- Silhouette scores were low (about 0.09 for every k from 5 to 14): the clusters are real but not well separated.

## What clustering discovered

The LLM named the 7 clusters from their most typical reviews (1 request). It picks quotes **by number** from the reviews it was shown, rather than writing them, so a quote cannot be invented; every number is checked against its cluster (14 of 14 real). Full table: [eval/cluster_names.md](eval/cluster_names.md).

| Cluster | Reviews | Most common labelled themes |
|---|---|---|
| Highly satisfied users | 330 | praise |
| Publishing and draft management bugs | 327 | publishing_sync, feature_request (mixed) |
| Feature requests and UI tweaks | 306 | feature_request, editor |
| General appreciation | 273 | praise |
| **Recent update breaks functionality** | 272 | crash_performance, publishing_sync |
| Image upload failures | 203 | media |
| Self-hosted login failures | 194 | login |

The most useful cluster is one the labels did not have: **"recent update breaks functionality"**, 272 reviews that blame the latest release, whatever broke. That is a release-quality signal a team would want to see, and the hand-made theme list missed it. Clustering also split praise in two (short thanks vs detailed praise), and never separated `editor` as its own cluster. Cluster names describe the most typical reviews, not every review: the "publishing" cluster is a mix.

## The weekly digest

Every Monday a GitHub Actions job builds the digest and posts it to Slack. The dataset ends in 2017, so each week it replays a different historical week and says so. It has **no LLM in it**: every number is counted and every quote is copied from a review, so it cannot invent a claim. The job uses only Python's standard library, and theme labels come from `labels/predicted_themes.csv` (review id and theme only), produced locally by the classifier.

Example (week of 11 July 2016):

```
Weekly feedback digest: WordPress Android reviews, week of 11 Jul 2016 (replayed from the dataset)
50 reviews (previous 4 weeks averaged 38/week) · average rating 3.3★

• Feature requests: 7 (usually 2.8) ▲
• Media uploads: 10 (usually 6.8) ▲
• Editor: 9 (usually 6.5) ▲
• Praise: 12 (usually 10.5)
...
Rising this week, in customers' words:
Media uploads
> Unable to upload pictures and shuts down. This application is not allowing me to upload pictures…
Editor
> I cannot even see what to write. Half of my page is hidden by another half. How do I fix this?????

Themes are assigned automatically: they match the reference labels about 7 times in 10, and people often disagree about themes too, so treat small changes with care.
```

## Run it

```bash
uv sync                                         # Python 3.13 (fastembed needs onnxruntime)
uv run python scripts/get_data.py               # downloads the reviews (43 MB, once)
uv run pytest
uv run python scripts/eval_keywords.py
uv run python scripts/eval_clusters.py          # first run downloads the embedding model (~130 MB)
uv run python scripts/assign_themes.py          # trains the classifier, labels every review
uv run python scripts/name_clusters.py          # 1 Groq request; needs GROQ_API_KEY in .env
uv run python scripts/digest.py --week 2016-07-11
```

Theme definitions and hard cases: [docs/themes.md](docs/themes.md).

## Limitations
- **The 200 labels were made by an AI annotator** (Claude) following docs/themes.md; a human labelled 40 of them blind and agreed on 22 (κ 0.47). All accuracy figures above are agreement with the AI labels, so they are an upper estimate of how often a person would agree with the system.
- 200 labels across 8 themes leaves some themes with 13 to 15 examples, so per-theme scores are noisy.
- One theme per review: reviews that raise two issues are forced into one, and the human check shows this is where annotators disagree most. Multi-label themes are the obvious next step.
- The classifier is about 72% accurate, so week-to-week changes of one or two reviews are noise; the digest flags a theme only when it is at least 2 above its usual level, and says how accurate the themes are.
- The reviews are from 2016 to 2017, of one open-source app.