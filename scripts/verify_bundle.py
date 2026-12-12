#!/usr/bin/env python3
"""Verify the new code bundle and the pinned original v1.0.0 release."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "malaria_ssl_budget_matched_reproducibility-v1.0.0"
RELEASE_COMMIT = "0e3a83d0fa5db71fec55933c7032604a57b26812"


def main() -> None:
    manifest = ROOT / "SHA256SUMS.txt"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise RuntimeError("Empty SHA-256 manifest")
    for line in lines:
        digest, rel = line.split("  ", 1)
        path = ROOT / rel
        if Path(rel).is_absolute() or ".." in Path(rel).parts or not path.is_file():
            raise RuntimeError(f"Missing or unsafe path: {rel}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise RuntimeError(f"SHA-256 mismatch: {rel}")
    tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"]).split(b"\0")
    tracked_paths = {x.decode() for x in tracked if x and x.decode() != "malaria_ssl_budget_matched_reproducibility-v1.0.0" and not x.decode().startswith("malaria_ssl_budget_matched_reproducibility-v1.0.0/") and x.decode() != "SHA256SUMS.txt"}
    manifested_paths = {line.split("  ", 1)[1] for line in lines}
    missing_entries = tracked_paths - manifested_paths
    stale_entries = manifested_paths - tracked_paths
    if missing_entries or stale_entries:
        raise RuntimeError(f"Manifest coverage mismatch: missing={len(missing_entries)}, stale={len(stale_entries)}")
    commit = subprocess.check_output(
        ["git", "-C", str(RELEASE), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != RELEASE_COMMIT:
        raise RuntimeError(f"Original release commit mismatch: {commit}")
    sources = {
        "resnet18_1_10_false": ("scores", "*.npz", 240),
        "resnet18_3_5_7_false": ("scores", "*.npz", 360),
        "convnext_1_10": ("scores", "*.csv.gz", 240),
        "convnext_3_5_7": ("scores", "*.csv.gz", 360),
        "supervised_100": (".", "*.npz", 200),
    }
    total = 0
    for name, (subdir, pattern, count) in sources.items():
        folder = ROOT / "raw_predictions" / name
        actual = len(list((folder / subdir).rglob(pattern))) if subdir != "." else len(list(folder.rglob(pattern)))
        if actual != count:
            raise RuntimeError(f"{name}: expected {count} predictions, found {actual}")
        total += actual
        manifest = folder / "SHA256SUMS"
        listed = set()
        for line in manifest.read_text(encoding="utf-8").splitlines():
            digest, rel = line.split("  ", 1)
            rel_path = Path(rel)
            if rel_path.is_absolute() or ".." in rel_path.parts or rel in listed:
                raise RuntimeError(f"{name}: unsafe/duplicate internal-manifest path: {rel}")
            listed.add(rel)
            file = folder / rel_path
            if not file.is_file():
                raise RuntimeError(f"{name}: missing internal artifact: {rel}")
            with file.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise RuntimeError(f"{name}: internal SHA-256 mismatch: {rel}")
        actual_files = {f.relative_to(folder).as_posix() for f in folder.rglob("*")
                        if f.is_file() and f.name != "SHA256SUMS"}
        if listed != actual_files:
            raise RuntimeError(f"{name}: internal-manifest coverage mismatch: missing={len(actual_files-listed)}, stale={len(listed-actual_files)}")
    if total != 1400:
        raise RuntimeError(f"Expected exactly 1,400 authorized prediction files, found {total}")
    subprocess.run(
        [sys.executable, str(RELEASE / "scripts" / "verify_release.py")],
        check=True,
    )
    subprocess.run([sys.executable, str(ROOT / "scripts" / "consolidate_authorized_outputs.py"), "--verify-only"], check=True)
    print(f"Verified {len(lines)} new files and original release {commit}")


if __name__ == "__main__":
    main()
