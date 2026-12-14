"""Regression checks for Doxygen's case-distinct namespace links."""

import tempfile
import unittest
from pathlib import Path

from check_doxygen_artifact import check_namespace_links


class NamespaceLinkTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for filename, label in (("namespace_utilities.html", "Utilities"),
                                ("namespaceutilities.html", "utilities")):
            (self.root / filename).write_text(
                f"<title>NeuroNet: {label} Namespace Reference</title>", encoding="utf-8")
        self.index = self.root / "namespaces.html"
        self.links = (
            '<a href="namespace_utilities.html"><span>Utilities</span></a>'
            '<a href="namespaceutilities.html">utilities</a>'
        )

    def test_matching_links(self):
        self.index.write_text(self.links, encoding="utf-8")
        check_namespace_links(self.root)

    def test_incorrect_links(self):
        swapped = ('<a href="namespaceutilities.html">Utilities</a>'
                   '<a href="namespace_utilities.html">utilities</a>')
        for index in (swapped, self.links.replace("href=", "data-href=", 1),
                      self.links + '<a href="namespaceutilities.html">Utilities</a>'):
            with self.subTest(index=index):
                self.index.write_text(index, encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, "Utilities"):
                    check_namespace_links(self.root)


if __name__ == "__main__":
    unittest.main()
