"""Download the reviews from the dataset's own repository and keep the WordPress app's.

    uv run python scripts/get_data.py
"""

import urllib.request

from feedback_themes.data import APP, RAW, REVIEWS, SOURCE_URL, prepare

if not RAW.exists():
    RAW.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {SOURCE_URL} (about 43 MB)...")
    urllib.request.urlretrieve(SOURCE_URL, RAW)
n = prepare()
print(f"Wrote {REVIEWS}: {n} reviews of {APP}")
