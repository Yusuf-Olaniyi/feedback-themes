"""Baseline: keyword lists per theme, checked in a fixed order; the first match wins."""

import re

PATTERNS = [
    ("crash_performance", r"crash|freez|\bslow|\blag|hang|won'?t (even )?open|not working|stopped working|force(d)? clos"),
    ("login", r"log ?in|sign ?in|password|credential|jetpack|self.?hosted|\baccount"),
    ("media", r"image|photo|picture|\bpics?\b|upload|\bmedia\b|video|gallery|featured"),
    ("publishing_sync", r"publish|refresh|\bsync|draft|\blost\b|disappear|deleted|fetch|connect"),
    ("editor", r"editor|format|\bfont|colou?r|\bbold|italic|html|more tag|read more|caption|typing|cursor"),
    ("feature_request", r"please add|\boption\b|feature|would be nice|\bwish|search|plugin|\btheme|multiple|switch"),
    ("praise", r"love|great|awesome|amazing|\beasy|excellent|\bbest\b|\bnice\b|\bgood\b|perfect|useful"),
]
COMPILED = [(theme, re.compile(p, re.I)) for theme, p in PATTERNS]


def keyword_theme(text: str) -> str:
    for theme, pattern in COMPILED:
        if pattern.search(text):
            return theme
    return "other"
