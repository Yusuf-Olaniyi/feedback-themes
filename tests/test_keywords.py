import pytest

from feedback_themes.data import load_labels
from feedback_themes.keywords import keyword_theme
from feedback_themes.themes import THEMES


@pytest.mark.parametrize("text, theme", [
    ("The app crashes every time I open the editor", "crash_performance"),
    ("I cannot log in to my self hosted site", "login"),
    ("Upload of photos stops at 90%", "media"),
    ("My posts won't publish", "publishing_sync"),
    ("Please bring back the read more button in the editor", "editor"),
    ("Please add a search button", "feature_request"),
    ("So easy to use, love it", "praise"),
    ("How do I earn money from my blog", "other"),
])
def test_keyword_theme(text, theme):
    assert keyword_theme(text) == theme


def test_labels_file_is_valid():
    labels = load_labels()
    assert len(labels) == 200 and set(labels.values()) <= set(THEMES)
