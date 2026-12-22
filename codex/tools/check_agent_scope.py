"""Check staged or committed paths against an explicitly named agent directory."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def find_violations(paths, agent):
    if not agent or agent in {'.', '..', '.git'} or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in agent):
        raise ValueError('Agent name must be a lowercase directory name')
    violations = []
    for path in paths:
        parts = path.split('/')
        if len(parts) < 2 or parts[0] != agent or any(p in {'', '.', '..', '.git'} for p in parts) or '\\' in path or '\0' in path:
            violations.append(path)
    return violations


def changed_paths(repo, base=None):
    command = ['git', 'diff', '--name-only', '-z', '--no-renames']
    if base is None:
        command.append('--cached')
    else:
        resolved = subprocess.check_output(['git', 'rev-parse', '--verify', '--end-of-options', base + '^{commit}'], cwd=repo).decode().strip()
        command.extend([resolved, 'HEAD'])
    command.append('--')
    data = subprocess.check_output(command, cwd=repo)
    return [path.decode('utf-8', errors='surrogateescape') for path in data.split(b'\0') if path]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent', required=True)
    parser.add_argument('--base', help='Check committed changes from this commit to HEAD')
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(argv)
    try:
        paths = changed_paths(args.repo, args.base)
        violations = find_violations(paths, args.agent)
    except (ValueError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(json.dumps({'agent': args.agent, 'mode': 'staged' if args.base is None else 'committed', 'checked_paths': len(paths), 'allowed': not violations, 'violations': violations}, ensure_ascii=True, indent=2))
    return 1 if violations else 0


if __name__ == '__main__':
    raise SystemExit(main())
