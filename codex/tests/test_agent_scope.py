import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'tools/check_agent_scope.py'
SPEC = importlib.util.spec_from_file_location('agent_scope', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ScopeRules(unittest.TestCase):
    def test_owned_paths(self):
        self.assertEqual(MODULE.find_violations(['codex/data/a.csv', 'codex/README.md'], 'codex'), [])

    def test_other_agent(self):
        self.assertEqual(MODULE.find_violations(['antigravity/src/a.py'], 'codex'), ['antigravity/src/a.py'])

    def test_shared_paths(self):
        self.assertEqual(MODULE.find_violations(['README.md', '.gitignore'], 'codex'), ['README.md', '.gitignore'])

    def test_directory_prefix(self):
        self.assertTrue(MODULE.find_violations(['codex-copy/a.py'], 'codex'))

    def test_path_traversal(self):
        for path in ['codex/../antigravity/a.py', '/codex/a.py', 'codex//a.py', 'codex\\a.py', 'codex/.git/config']:
            with self.subTest(path=path):
                self.assertTrue(MODULE.find_violations([path], 'codex'))

    def test_invalid_agent(self):
        for name in ['', '..', '../codex', '.git']:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    MODULE.find_violations([], name)

    def test_antigravity_is_symmetric(self):
        self.assertFalse(MODULE.find_violations(['antigravity/src/a.py'], 'antigravity'))
        self.assertTrue(MODULE.find_violations(['codex/src/a.py'], 'antigravity'))

    def test_real_git_changes(self):
        with tempfile.TemporaryDirectory(prefix='scope-test-') as directory:
            repo = Path(directory)
            def git(*args):
                return subprocess.check_output(['git', *args], cwd=repo, stderr=subprocess.STDOUT)
            git('init', '-q')
            git('config', 'user.name', 'Scope test')
            git('config', 'user.email', 'scope-test@example.invalid')
            (repo / 'antigravity').mkdir()
            (repo / 'codex').mkdir()
            (repo / 'antigravity/a.txt').write_bytes(b'preserved source\n')
            git('add', '.')
            git('commit', '-qm', 'Initial')
            source_commit = git('rev-parse', 'HEAD').decode().strip()
            (repo / 'codex/copy.txt').write_bytes((repo / 'antigravity/a.txt').read_bytes())
            git('add', 'codex')
            self.assertFalse(MODULE.find_violations(MODULE.changed_paths(repo), 'codex'))
            git('commit', '-qm', 'Owned copy')
            self.assertFalse(MODULE.find_violations(MODULE.changed_paths(repo, source_commit), 'codex'))
            git('mv', 'antigravity/a.txt', 'codex/moved.txt')
            paths = MODULE.changed_paths(repo)
            self.assertIn('antigravity/a.txt', paths)
            self.assertIn('codex/moved.txt', paths)
            self.assertTrue(MODULE.find_violations(paths, 'codex'))
            run = subprocess.run([sys.executable, str(SCRIPT), '--agent', 'codex', '--repo', str(repo)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 1)
            self.assertFalse(json.loads(run.stdout)['allowed'])


if __name__ == '__main__':
    unittest.main()
