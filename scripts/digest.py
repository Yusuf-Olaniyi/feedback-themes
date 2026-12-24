"""Build the weekly digest and print it, or post it to Slack with --post.

    uv run python scripts/digest.py --week 2016-09-12
    uv run python scripts/digest.py --post          # replays a different past week each real week

The dataset ends in May 2017, so the scheduled job replays history: each real week it picks
one of the dataset's weeks in turn and says so in the message.
"""

import argparse
import json
import os
import sys
import urllib.request
from datetime import date

from feedback_themes.data import REVIEWS, load_reviews
from feedback_themes.digest import build, load_themes, monday, to_slack

parser = argparse.ArgumentParser()
parser.add_argument("--week", type=date.fromisoformat, help="any date in the week to report (default: replay)")
parser.add_argument("--post", action="store_true", help="post to SLACK_WEBHOOK_URL instead of only printing")
args = parser.parse_args()

if not REVIEWS.exists():
    sys.exit("Run scripts/get_data.py first.")
reviews = load_reviews()
weeks = sorted({monday(r.day) for r in reviews})[4:-1]      # need 4 weeks of history; skip the partial last week
week = args.week or weeks[date.today().isocalendar().week * 7 % len(weeks)]
text = to_slack(build(reviews, load_themes(), week))
print(text)

if args.post:
    url = os.environ.get("SLACK_WEBHOOK_URL")
    if not url:
        sys.exit("SLACK_WEBHOOK_URL is not set")
    req = urllib.request.Request(url, data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        print(f"\nPosted to Slack: {resp.status}")
