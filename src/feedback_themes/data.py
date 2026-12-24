"""Reviews of the WordPress Android app from the 'Android Apps and User Feedback' dataset
(Grano et al., 2017; github.com/sealuzh/user_quality).

The dataset has no stated licence, so this repo does not redistribute review text: it stores
only review ids and labels, and scripts/get_data.py downloads the reviews from the source.
"""

import csv
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

SOURCE_URL = "https://raw.githubusercontent.com/sealuzh/user_quality/master/csv_files/reviews.csv"
APP = "org.wordpress.android"
MIN_WORDS = 8                       # "Great app!" says nothing about a theme
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "reviews_raw.csv"
REVIEWS = ROOT / "data" / "reviews.csv"
LABELS = ROOT / "labels"


@dataclass(frozen=True)
class Review:
    id: str
    day: date
    star: int
    text: str


def prepare(raw: Path = RAW, out: Path = REVIEWS) -> int:
    """Keep the app's reviews with at least MIN_WORDS words, whitespace tidied, duplicates dropped."""
    seen, kept = set(), []
    with open(raw, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["package_name"] != APP:
                continue
            text = re.sub(r"\s+", " ", row["review"]).strip()
            if len(text.split()) < MIN_WORDS or text in seen:
                continue
            seen.add(text)
            day = datetime.strptime(row["date"], "%B %d %Y").date()
            kept.append((row["id"], day.isoformat(), row["star"], text))
    kept.sort(key=lambda r: r[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "date", "star", "text"])
        w.writerows(kept)
    return len(kept)


def load_reviews(path: Path = REVIEWS) -> list[Review]:
    with open(path, encoding="utf-8", newline="") as f:
        return [Review(r["id"], date.fromisoformat(r["date"]), int(r["star"]), r["text"]) for r in csv.DictReader(f)]


def load_labels(name: str = "themes_ai.csv") -> dict[str, str]:
    from feedback_themes.themes import THEMES
    with open(LABELS / name, encoding="utf-8", newline="") as f:
        labels = {r["id"]: r["theme"].strip() for r in csv.DictReader(f)}
    bad = {t for t in labels.values() if t not in THEMES}
    if bad:
        raise ValueError(f"{name}: unknown themes {bad}")
    return labels
