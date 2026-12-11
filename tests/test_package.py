"""Check that HRX packaging builds the requested source revision."""

from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from ci_scripts.execute.prepare import package_hrx as package


class PackageTests(unittest.TestCase):
    def test_revision_rejects_refs_and_mismatched_checkout(self):
        with self.assertRaises(ValueError):
            package.check_revision(Path("unused"), "master")
        with patch.object(package, "run", return_value=subprocess.CompletedProcess([], 0, "a" * 40)):
            package.check_revision(Path("unused"), "a" * 40)
            with self.assertRaises(ValueError):
                package.check_revision(Path("unused"), "b" * 40)


if __name__ == "__main__":
    unittest.main()
