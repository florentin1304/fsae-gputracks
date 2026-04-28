#!/usr/bin/env python3
"""
Make the `external/random-track-generator` submodule importable as a normal
Python package (`import random_track_generator`) by installing a .pth file into
the current user's site-packages.

Why: the submodule currently isn't installable via pip on Python 3.10
(declares requires-python>=3.11) and doesn't support editable installs (PEP 660).
This .pth approach is lightweight and keeps the submodule unmodified.
"""

from __future__ import annotations

import site
from pathlib import Path


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    submodule = repo_root / "external" / "random-track-generator"
    pkg_dir = submodule / "random_track_generator"

    if not pkg_dir.exists():
        raise SystemExit(
            "random-track-generator submodule not found.\n"
            "Run:\n"
            "  git submodule update --init --recursive -- external/random-track-generator"
        )

    user_site = Path(site.getusersitepackages())
    user_site.mkdir(parents=True, exist_ok=True)

    pth_path = user_site / "fsae_gputracks_random_track_generator.pth"
    pth_path.write_text(str(submodule) + "\n")

    print("Installed:", pth_path)
    print("Added to import path:", submodule)
    print("Test with: python3 -c \"import random_track_generator; print(random_track_generator.__file__)\"")


if __name__ == "__main__":
    main()

