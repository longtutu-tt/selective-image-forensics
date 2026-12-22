"""Verify byte preservation for every file in the agent migration manifest."""

import hashlib
import json
from pathlib import Path


def main():
    repo = Path(__file__).resolve().parents[2]
    record = repo / 'codex/docs/repository-isolation-2026-12-22'
    manifest = json.loads((record / 'migration_manifest.json').read_text(encoding='utf-8'))
    failures = []
    for row in manifest['files']:
        path = (repo / row['destination']).resolve()
        if not path.is_relative_to(repo) or not path.is_file():
            failures.append({'path': row['destination'], 'problem': 'missing or outside repository'})
            continue
        data = path.read_bytes()
        if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
            failures.append({'path': row['destination'], 'problem': 'content changed'})
    result = {'files': len(manifest['files']), 'unchanged': len(manifest['files']) - len(failures), 'failures': failures}
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
