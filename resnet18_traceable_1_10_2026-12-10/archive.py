#!/usr/bin/env python3
"""Archive the completed ResNet reevaluation and its audit without changing inputs."""
from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
ZIP = HERE / 'ResNet-18 reevaluation traceable 1-10.zip'


def sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main() -> None:
    if ZIP.exists():
        raise FileExistsError(f'Refusing to overwrite: {ZIP}')
    scores = sorted((OUT / 'scores').rglob('*.npz'))
    if len(scores) != 240:
        raise ValueError(f'Expected 240 scores, found {len(scores)}')
    required = [OUT / 'checkpoint_manifest.csv', OUT / 'old_vs_new.csv',
                OUT / 'new_metrics.csv', OUT / 'comparison_report.json',
                OUT / 'SHA256SUMS', HERE / 'crossdomain.py', HERE / 'compare.py',
                HERE / 'archive.py',
                HERE / 'run_external.sh', HERE / 'FROZEN_SHA256.txt', HERE / 'README.md']
    missing = [p for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing audit files: {missing}')
    all_files = sorted(scores + required)
    with ZipFile(ZIP, 'x', compression=ZIP_DEFLATED, compresslevel=6,
                 allowZip64=True) as archive:
        for path in all_files:
            archive.write(path, path.relative_to(HERE))
        manifest = ''.join(f'{sha(path)}  {path.relative_to(HERE)}\n'
                           for path in all_files)
        archive.writestr('ARCHIVE_SHA256SUMS.txt', manifest)
    with ZipFile(ZIP) as archive:
        if archive.testzip() is not None:
            raise ValueError(f'ZIP integrity check failed: {ZIP}')
        for line in archive.read('ARCHIVE_SHA256SUMS.txt').decode().splitlines():
            digest, name = line.split('  ', 1)
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f'ZIP SHA-256 mismatch: {name}')
    print(f'ARCHIVED {len(scores)} scores and audit files: {ZIP}', flush=True)


if __name__ == '__main__':
    main()
