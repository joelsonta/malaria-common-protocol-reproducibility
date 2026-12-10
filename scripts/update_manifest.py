#!/usr/bin/env python3
"""Refresh SHA256SUMS.txt for tracked files outside the pinned submodule."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMODULE = "malaria_ssl_budget_matched_reproducibility-v1.0.0/"


def main() -> None:
    names = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"])
    lines = []
    for raw in sorted(filter(None, names.split(b"\0"))):
        name = raw.decode("utf-8")
        path = ROOT / name
        if name == "SHA256SUMS.txt" or name.startswith(SUBMODULE) or not path.is_file():
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        lines.append(f"{digest}  {name}\n")
    (ROOT / "SHA256SUMS.txt").write_text("".join(lines), encoding="utf-8")
    print(f"Updated {len(lines)} SHA-256 entries")


if __name__ == "__main__":
    main()
