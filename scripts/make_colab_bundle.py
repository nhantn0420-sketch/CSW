"""Zip the project source (no data, weights, results or venv) for upload to Google Drive / Colab.

Usage::

    python scripts/make_colab_bundle.py [--out dist/yelp_regression_code.zip]
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIRS = ["src", "configs", "tests", "demo", "notebooks", "docs", "scripts"]
INCLUDE_FILES = ["pyproject.toml", "requirements.txt", "requirements-lock.txt", "README.md",
                 "THIRD_PARTY_NOTICES.md", "PROJECT_PLAN_YELP_REGRESSION.md", ".gitignore"]
EXCLUDE_PARTS = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache"}
EXCLUDE_SUFFIXES = {".pyc", ".egg-info"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "dist" / "yelp_regression_code.zip"))
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    files = [ROOT / f for f in INCLUDE_FILES if (ROOT / f).is_file()]
    for d in INCLUDE_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and not (EXCLUDE_PARTS & set(p.parts)) and p.suffix not in EXCLUDE_SUFFIXES \
                    and not any(part.endswith(".egg-info") for part in p.parts):
                files.append(p)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    print(f"Wrote {out} ({len(files)} files, {out.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
