"""Regression tests for the CI check, independent of the built extension."""
import sys
import unittest
import xml.etree.ElementTree as ET

from check_python_ctest import REQUIRED, verify


class PythonCTestTests(unittest.TestCase):
    def setUp(self):
        self.tests = [{"name": name, "command": [sys.executable]} for name in REQUIRED]
        self.results = ET.Element("testsuite")
        for name in REQUIRED:
            ET.SubElement(self.results, "testcase", name=name, status="run")

    def test_complete(self):
        verify(self.tests, self.results, sys.executable)

    def test_missing_or_duplicate_registration(self):
        for tests in (self.tests[1:], self.tests + self.tests[:1]):
            with self.assertRaisesRegex(ValueError, "one registration"):
                verify(tests, self.results, sys.executable)

    def test_wrong_interpreter(self):
        self.tests[0]["command"] = [__file__]
        with self.assertRaisesRegex(ValueError, REQUIRED[0]):
            verify(self.tests, self.results, sys.executable)

    def test_missing_or_duplicate_result(self):
        case = self.results[0]
        self.results.remove(case)
        with self.assertRaisesRegex(ValueError, "one result"):
            verify(self.tests, self.results, sys.executable)
        self.results.extend([case, case])
        with self.assertRaisesRegex(ValueError, "one result"):
            verify(self.tests, self.results, sys.executable)

    def test_disabled_or_skipped(self):
        for status in ("disabled", "notrun"):
            self.results[0].set("status", status)
            with self.assertRaisesRegex(ValueError, "did not pass"):
                verify(self.tests, self.results, sys.executable)

    def test_unsuccessful_run(self):
        for tag in ("skipped", "failure", "error"):
            child = ET.SubElement(self.results[0], tag)
            with self.assertRaisesRegex(ValueError, "did not pass"):
                verify(self.tests, self.results, sys.executable)
            self.results[0].remove(child)


if __name__ == "__main__":
    unittest.main()
