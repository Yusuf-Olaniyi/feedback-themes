"""The weekly digest: theme counts this week vs the previous 4 weeks, with real quotes.

Standard library only, so the scheduled job installs nothing. No LLM: every number is counted
and every quote is copied from a review, so the digest cannot contain an invented claim.
"""

import csv
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from feedback_themes.data import LABELS, Review, load_reviews
from feedback_themes.themes import THEMES

# Measured by scripts/eval_clusters.py (embeddings + logistic regression, 5-fold CV on the 200 labels).
ACCURACY_NOTE = ("Themes are assigned automatically: they match the reference labels about 7 times in 10, "
                 "and people often disagree about themes too, so treat small changes with care.")
PROBLEM_THEMES = [t for t in THEMES if t not in ("praise", "other")]
TITLES = {"crash_performance": "Crashes and speed", "login": "Login and site connection", "media": "Media uploads",
          "publishing_sync": "Publishing and sync", "editor": "Editor", "feature_request": "Feature requests",
          "praise": "Praise", "other": "Other"}


def monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


@dataclass
class Digest:
    week: date
    total: int
    baseline_total: float
    avg_star: float
    rows: list[tuple[str, int, float]]        # theme, count this week, weekly average over previous 4 weeks
    quotes: dict[str, list[str]]


def load_themes(path: Path = LABELS / "predicted_themes.csv") -> dict[str, str]:
    with open(path, encoding="utf-8", newline="") as f:
        return {r["id"]: r["theme"] for r in csv.DictReader(f)}


def shorten(text: str, limit: int = 180) -> str:
    """Cut at a word boundary; the shortened quote is still an exact prefix of the review."""
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


def build(reviews: list[Review], themes: dict[str, str], week: date) -> Digest:
    week = monday(week)
    this = [r for r in reviews if monday(r.day) == week and r.id in themes]
    before = [r for r in reviews if week - timedelta(weeks=4) <= monday(r.day) < week and r.id in themes]
    now, then = Counter(themes[r.id] for r in this), Counter(themes[r.id] for r in before)
    rows = sorted(((t, now[t], then[t] / 4) for t in THEMES), key=lambda r: -(r[1] - r[2]))
    quotes = {}
    for t in PROBLEM_THEMES:
        # The most negative reviews of the theme this week, shortest first, as evidence.
        pool = sorted((r for r in this if themes[r.id] == t), key=lambda r: (r.star, len(r.text)))
        quotes[t] = [shorten(r.text) for r in pool[:2]]
    avg = sum(r.star for r in this) / len(this) if this else 0.0
    return Digest(week, len(this), len(before) / 4, avg, rows, quotes)


def to_slack(d: Digest) -> str:
    def esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    lines = [f":bar_chart: *Weekly feedback digest: WordPress Android reviews, week of {d.week:%d %b %Y}* (replayed from the dataset)",
             f"{d.total} reviews (previous 4 weeks averaged {d.baseline_total:.0f}/week) · average rating {d.avg_star:.1f}★", ""]
    for theme, n, avg in d.rows:
        if n == 0 and avg < 0.5:
            continue
        change = n - avg
        arrow = ":small_red_triangle:" if change >= 2 and theme in PROBLEM_THEMES else ""
        lines.append(f"• *{TITLES[theme]}*: {n} (usually {avg:.1f}) {arrow}")
    rising = [t for t, n, avg in d.rows if t in PROBLEM_THEMES and n - avg >= 2 and d.quotes[t]]
    if rising:
        lines += ["", "*Rising this week, in customers' words:*"]
        for t in rising[:3]:
            lines.append(f"_{TITLES[t]}_")
            lines += [f">{esc(q)}" for q in d.quotes[t]]
    lines += ["", f"_{ACCURACY_NOTE}_"]
    return "\n".join(lines)