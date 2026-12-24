from datetime import date, timedelta

import numpy as np
import pytest

from feedback_themes.data import Review
from feedback_themes.digest import build, shorten, to_slack
from feedback_themes.naming import ClusterName, ClusterNames, check_quotes, typical_reviews


def test_digest_counts_and_quotes_are_real():
    wk = date(2016, 9, 12)
    reviews, themes = [], {}
    for w in range(1, 5):                                     # 4 quiet weeks: 1 login review each
        reviews.append(Review(f"old{w}", wk - timedelta(weeks=w), 3, "can't log in sometimes"))
        themes[f"old{w}"] = "login"
    for i in range(5):                                         # this week: 5 login complaints
        reviews.append(Review(f"n{i}", wk + timedelta(days=i % 3), 1 + i % 2, f"login broken after update number {i}"))
        themes[f"n{i}"] = "login"
    d = build(reviews, themes, wk + timedelta(days=2))
    row = {t: (n, avg) for t, n, avg in d.rows}
    assert d.total == 5 and row["login"] == (5, 1.0)
    texts = {r.text for r in reviews}
    assert all(q in texts for q in d.quotes["login"])        # quotes are copied, never written
    msg = to_slack(d)
    assert "Login and site connection" in msg and "Rising this week" in msg


def test_shorten_keeps_an_exact_prefix():
    text = "word " * 100
    s = shorten(text)
    assert s.endswith("…") and text.startswith(s[:-1])


def test_quote_numbers_must_belong_to_the_cluster():
    samples = {0: [(1, "a"), (2, "b")], 1: [(3, "c"), (4, "d")]}
    ok = ClusterNames(clusters=[ClusterName(cluster=0, name="x", summary="s", quote_ids=[1, 2]),
                                ClusterName(cluster=1, name="y", summary="s", quote_ids=[4])])
    assert check_quotes(ok, samples) == {0: ["a", "b"], 1: ["d"]}
    bad = ClusterNames(clusters=[ClusterName(cluster=0, name="x", summary="s", quote_ids=[3]),
                                 ClusterName(cluster=1, name="y", summary="s", quote_ids=[4])])
    with pytest.raises(ValueError):
        check_quotes(bad, samples)


def test_typical_reviews_are_numbered_and_from_their_cluster():
    x = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], dtype=float)
    s = typical_reviews(x, np.array([0, 0, 1, 1]), ["a", "b", "c", "d"], 2)
    assert {t for _, t in s[0]} == {"a", "b"} and [n for n, _ in s[0] + s[1]] == [1, 2, 3, 4]
