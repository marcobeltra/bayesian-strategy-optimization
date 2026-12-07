"""Verify distributed artifacts without modifying the repository (stdlib only)."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import re

ROOT = Path(__file__).resolve().parents[1]

def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def verify(manifest):
    entries = {}
    for line in (ROOT / manifest).read_text(encoding='utf-8').splitlines():
        match = re.fullmatch(r'([a-f0-9]{64})  (.+)', line)
        if not match:
            raise ValueError(f'Invalid manifest line: {line}')
        digest, name = match.groups()
        p = PurePosixPath(name)
        if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name or name in entries:
            raise ValueError(f'Invalid or repeated path: {name}')
        file = ROOT / name
        if not file.is_file() or file.is_symlink() or not file.resolve().is_relative_to(ROOT):
            raise ValueError(f'Missing or unsafe file: {name}')
        if sha256(file) != digest:
            raise ValueError(f'Hash mismatch: {name}')
        entries[name] = digest
    print(f'PASS: {manifest}: {len(entries)} hashes verified')
    return entries

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-only', action='store_true', help='Verify code, protocols and editorial source files only')
    args = parser.parse_args()
    try:
        verify('SHA256_SOURCE.txt')
        if not args.source_only:
            verify('SHA256SUMS.txt')
    except (OSError, ValueError) as exc:
        parser.exit(1, f'ERROR: {exc}\n')
