"""Verify the checked-in package files using only the Python standard library."""
from pathlib import Path
import hashlib
import json
import sys


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
    errors = []
    for entry in manifest['files']:
        path = (root / entry['path']).resolve()
        if not path.is_relative_to(root):
            errors.append(f"Invalid manifest path: {entry['path']}")
        elif not path.is_file():
            errors.append(f"Missing: {entry['path']}")
        elif path.stat().st_size != entry['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            errors.append(f"Changed: {entry['path']}")
    if errors:
        print('\n'.join(errors))
        return 1
    print(f"Verified {len(manifest['files'])} packaged files. No missing or changed files.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
