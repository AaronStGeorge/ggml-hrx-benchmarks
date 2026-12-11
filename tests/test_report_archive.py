"""Exercise the archive CLI with independent checkouts and a local bare origin."""

import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "ci_scripts/render/archive.py"
PAGES = "refs/heads/gh-pages"


class ReportArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.origin = self.root / "origin.git"
        self.checkout = self.root / "source"
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        self.git(self.root, "init", "--bare", "-b", "main", self.origin)
        self.git(self.root, "clone", self.origin, self.checkout)
        (self.checkout / "source.txt").write_text("tracked source")
        self.git(self.checkout, "add", "source.txt")
        self.git(self.checkout, "-c", "user.name=Test", "-c", "user.email=test@example.org",
                 "commit", "-m", "Source")
        self.git(self.checkout, "push", "origin", "main")

    def git(self, repo, *args):
        return subprocess.run(["git", "-C", repo, *args], env=self.env, check=True,
                              capture_output=True, text=True).stdout.strip()

    def publish(self, run_id, body, *, success=True):
        report = self.checkout / "output" / "report.html"
        report.parent.mkdir(exist_ok=True)
        report.write_bytes(body)
        result = subprocess.run([sys.executable, SCRIPT, "--report", report.name, "--run-id", run_id],
                                cwd=report.parent, env=self.env, capture_output=True, text=True,
                                timeout=20)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stderr)
        return result

    def test_bootstrap_append_and_replace(self):
        (self.checkout / "source.txt").write_text("staged source change")
        self.git(self.checkout, "add", "source.txt")
        source_index = self.git(self.checkout, "write-tree")
        self.publish("101", b"first run")
        first = self.git(self.origin, "rev-parse", PAGES)
        self.assertEqual(self.git(self.origin, "rev-list", PAGES), first)
        self.assertEqual(self.git(self.origin, "ls-tree", "-r", "--name-only", PAGES),
                         "101/index.html")

        self.publish("202", b"second run")
        previous = self.git(self.origin, "rev-parse", PAGES)
        self.publish("101", b"revised page\r\n")
        updated = self.git(self.origin, "rev-parse", PAGES)
        self.assertEqual(self.git(self.origin, "diff", "--name-only", previous, updated),
                         "101/index.html")
        self.assertEqual(self.git(self.origin, "rev-parse", f"{updated}:101/index.html"),
                         self.git(self.checkout, "hash-object", "--no-filters", "output/report.html"))
        self.assertEqual(self.git(self.origin, "show", f"{updated}:202/index.html"), "second run")
        self.publish("101", b"revised page\r\n")
        self.assertEqual(self.git(self.origin, "rev-parse", PAGES), updated)
        self.assertEqual(self.git(self.checkout, "write-tree"), source_index)
        self.assertEqual(self.git(self.checkout, "branch", "--show-current"), "main")
        self.assertEqual(self.git(self.checkout, "rev-parse", "HEAD"),
                         self.git(self.origin, "rev-parse", "main"))

    def publish_with_competition(self):
        competitor = self.root / "competitor"
        self.git(self.root, "clone", "--depth=1", self.origin.as_uri(), competitor)
        self.git(competitor, "checkout", "--detach")
        (competitor / "report.html").write_text("competing report")
        publish = [sys.executable, str(SCRIPT), "--report", "report.html", "--run-id", "202"]
        hook = self.checkout / ".git/hooks/pre-push"
        # The first writer has already selected its parent. Publish the second
        # report from another checkout before the first push reaches the remote.
        hook.write_text("#!/bin/sh\nset -eu\nunset $(git rev-parse --local-env-vars)\n"
                        f"cd {shlex.quote(str(competitor))}\nexec {shlex.join(publish)}\n")
        hook.chmod(0o755)
        self.publish("101", b"first writer")
        self.assertEqual(self.git(self.origin, "show", f"{PAGES}:101/index.html"), "first writer")
        self.assertEqual(self.git(self.origin, "show", f"{PAGES}:202/index.html"), "competing report")
        self.assertEqual(self.git(self.origin, "diff", "--name-only", f"{PAGES}^", PAGES),
                         "101/index.html")

    def test_competing_bootstrap(self):
        self.publish_with_competition()
        self.assertEqual(self.git(self.origin, "rev-list", "--count", PAGES), "2")

    def test_competing_append(self):
        self.publish("303", b"existing page")
        self.publish_with_competition()
        self.assertEqual(self.git(self.origin, "show", f"{PAGES}:303/index.html"), "existing page")
        self.assertEqual(self.git(self.origin, "rev-list", "--count", PAGES), "3")

    def test_rejected_push_fails(self):
        hook = self.origin / "hooks/pre-receive"
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)
        failure = self.publish("101", b"page", success=False)
        self.assertIn("pre-receive hook declined", failure.stderr)
        self.assertEqual(self.git(self.origin, "branch", "--list", "gh-pages"), "")

    def test_run_id_must_be_numeric(self):
        failure = self.publish("../123", b"page", success=False)
        self.assertIn("--run-id must contain only decimal digits", failure.stderr)
        self.assertEqual(self.git(self.origin, "branch", "--list", "gh-pages"), "")


if __name__ == "__main__":
    unittest.main()
