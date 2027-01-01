"""Exercise scanner and release-gate failures without real credentials or devices."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
SCAN = ROOT / "tools/security/scan-repo.sh"
VERIFY = ROOT / "tools/verify-public.sh"


class ReleaseGates(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        (self.repo / "test.txt").write_text("fixture\n")
        subprocess.run(["git", "add", "test.txt"], cwd=self.repo, check=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@localhost",
                        "-c", "commit.gpgsign=false", "commit", "-qm", "test"],
                       cwd=self.repo, check=True)

    def scanner(self, name, command):
        path = self.repo / name
        path.write_text("#!/bin/sh\n" + command + "\n")
        path.chmod(0o700)

    def scan(self, *args):
        result = subprocess.run([str(SCAN), "--repo-root", str(self.repo), *args],
                                env=dict(os.environ, PATH=str(self.repo) + os.pathsep + os.environ["PATH"]),
                                capture_output=True)
        self.assertNotIn(b"private-fixture", result.stdout + result.stderr)
        return result.returncode

    def test_scanner_failure_is_not_a_clean_report(self):
        self.scanner("trufflehog", "exit 0")
        for command in ("exit 0", "echo private-fixture >&2; exit 3",
                        'while [ "$1" != --report-path ]; do shift; done; echo private-fixture > "$2"'):
            self.scanner("gitleaks", command)
            for args in ([], ["--history"]):
                with self.subTest(command=command, args=args):
                    self.assertEqual(self.scan(*args), 2)

    def test_pipeline_preserves_scanner_exit_and_rejects_bad_json(self):
        self.scanner("gitleaks", 'while [ "$1" != --report-path ]; do shift; done; echo "[]" > "$2"')
        self.scanner("trufflehog", "exit 0")
        self.assertEqual(self.scan(), 0)
        for command in ("exit 3", "echo private-fixture"):
            self.scanner("trufflehog", command)
            for args in ([], ["--history"]):
                self.assertEqual(self.scan(*args), 2)

    def test_no_empty_or_partial_candidate(self):
        for pattern, args in [("^unknown-stage$", []), ("[", []), ("formatting", ["--candidate"])]:
            result = subprocess.run([str(VERIFY), *args], capture_output=True,
                                    env=dict(os.environ, BMLLM_GATE_ONLY=pattern))
            self.assertEqual(result.returncode, 2)
            self.assertNotIn(b"verify-public: PASS", result.stderr)


if __name__ == "__main__":
    unittest.main()
