"""Package-level checks: version single-sourcing and public exports."""

import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


class TestPackage(unittest.TestCase):
    def _read(self, name):
        with open(os.path.join(ROOT, name)) as fh:
            return fh.read()

    def test_version_single_sourced(self):
        """pyproject takes the version from the package, not a copy."""
        import ss_aero_lib
        text = self._read("pyproject.toml")
        self.assertIsNone(re.search(r'^version = "', text, re.M))
        self.assertIn('dynamic = ["version"]', text)
        self.assertIn('version = { attr = "ss_aero_lib.__version__" }', text)
        self.assertRegex(ss_aero_lib.__version__, r"^\d+\.\d+\.\d+$")

    def test_version_documented_in_changelog(self):
        import ss_aero_lib
        self.assertIn("## [%s]" % ss_aero_lib.__version__,
                      self._read("CHANGELOG.md"))

    def test_public_exports(self):
        import ss_aero_lib
        for name in ss_aero_lib.__all__:
            self.assertTrue(hasattr(ss_aero_lib, name), name)
        self.assertIn("load_design", ss_aero_lib.__all__)
