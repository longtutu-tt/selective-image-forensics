"""Local pre-commit entry point configured for one agent workspace."""

import os
from pathlib import Path
import subprocess
import sys

from check_agent_scope import main


def run():
    repo = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel']).decode().strip())
    agent = os.environ.get('AGENT_WORKSPACE', '').strip()
    if not agent:
        result = subprocess.run(['git', 'config', '--local', '--get', 'agent.workspace'], capture_output=True, text=True)
        agent = result.stdout.strip()
    if not agent:
        print('Choose the actual agent workspace with git config --local agent.workspace codex or antigravity.', file=sys.stderr)
        return 2
    return main(['--repo', str(repo), '--agent', agent])


if __name__ == '__main__':
    raise SystemExit(run())
