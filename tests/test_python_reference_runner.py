"""Checks for extension provenance and executable documentation checks."""
from importlib.machinery import PathFinder
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import unittest


class ReferenceRunnerTests(unittest.TestCase):
    def run_reference(self, text, build_dir=None, fallback=None, site_root=None):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.md"
            reference.write_text(text, encoding="utf-8")
            env = dict(os.environ)
            if build_dir is not None:
                env["PYNEURONET_BUILD_DIR"] = str(build_dir)
            if fallback is not None:
                env["PYTHONPATH"] = str(fallback)
            runner = Path(__file__).with_name("test_python_reference.py")
            command = [sys.executable, "-O", str(runner), str(reference)]
            if site_root is not None:
                command[1:1] = ["-I", "-S"]
                command.extend(["--site-root", str(site_root)])
            return subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)

    @unittest.skipUnless(sys.platform == "linux", "Linux package layout")
    def test_package_search_uses_site_directories_in_order(self):
        paths = subprocess.check_output(
            [sys.executable, "-I", "-S", "-c",
             r"import site; print(*site.getsitepackages(), sep='\n')"],
            text=True, timeout=30).splitlines()
        extension = PathFinder.find_spec("pyneuronet", [os.environ["PYNEURONET_BUILD_DIR"]])
        example = "```python\nimport pyneuronet\n```\n"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sites = [root / Path(path).relative_to("/") for path in dict.fromkeys(paths)]
            misplaced = root / "misplaced"
            misplaced.mkdir()
            shutil.copy2(extension.origin, misplaced)
            result = self.run_reference(example, misplaced, site_root=root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Expected packaged pyneuronet", result.stderr)

            sites[-1].mkdir(parents=True)
            shutil.copy2(extension.origin, sites[-1])
            result = self.run_reference(example, sites[-1], site_root=root)
            self.assertEqual(result.returncode, 0, result.stderr)

            if len(sites) > 1:
                sites[0].mkdir(parents=True, exist_ok=True)
                (sites[0] / "pyneuronet.py").write_text(
                    'raise RuntimeError("shadow executed")', encoding="utf-8")
                result = self.run_reference(example, sites[-1], site_root=root)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Expected packaged pyneuronet", result.stderr)
                self.assertNotIn("shadow executed", result.stderr)

    @unittest.skipUnless(sys.platform == "linux", "Linux package layout")
    def test_deb_startup_finds_only_the_installed_extension(self):
        helper = Path(__file__).with_name("check_deb_startup.py")
        extension = PathFinder.find_spec("pyneuronet", [os.environ["PYNEURONET_BUILD_DIR"]])
        self.assertIsNotNone(extension, "Build pyneuronet before running the startup check")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prefix = root / "usr"
            reference = root / "reference.md"
            reference.write_text("```python\nimport pyneuronet\n```\n", encoding="utf-8")

            def check(destination):
                destination.mkdir(parents=True, exist_ok=True)
                shutil.copy2(extension.origin, destination)
                env = dict(os.environ, PYNEURONET_BUILD_DIR=str(destination),
                           PYTHONPATH=str(destination))
                return subprocess.run([sys.executable, "-I", "-S", helper, root, reference],
                                      env=env, capture_output=True, text=True, timeout=30)

            result = check(prefix / "misplaced")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Expected packaged pyneuronet", result.stderr)
            self.assertFalse(any(path.is_symlink() for path in prefix.rglob("*")))
            platlib = sysconfig.get_path("platlib", vars={"base": "", "platbase": ""})
            result = check(prefix / platlib.lstrip("/"))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Passed 1 Python reference block", result.stdout)
            self.assertFalse(any(path.is_symlink() for path in prefix.rglob("*")))

    def test_missing_extension_rejects_available_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            # A usable extension remains on PYTHONPATH, outside the selected build.
            result = self.run_reference("```python\npass\n```\n", directory,
                                        os.environ["PYNEURONET_BUILD_DIR"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Matching build-tree", result.stderr)

    def test_source_module_is_not_a_build_extension(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "pyneuronet.py").write_text(
                'raise RuntimeError("source substitute executed")', encoding="utf-8")
            result = self.run_reference("```python\npass\n```\n", directory)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Matching build-tree", result.stderr)
        self.assertNotIn("source substitute executed", result.stderr)

    def test_preloaded_fallback_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            # sitecustomize models a startup hook preloading an installed module.
            Path(directory, "sitecustomize.py").write_text(
                "import sys, types\n"
                "module = types.ModuleType('pyneuronet')\n"
                "module.__file__ = __file__\n"
                "sys.modules['pyneuronet'] = module\n", encoding="utf-8")
            result = self.run_reference("```python\npass\n```\n", fallback=directory)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Imported pyneuronet does not match", result.stderr)

    def test_missing_example_is_rejected(self):
        result = self.run_reference("No executable example.\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No Python examples", result.stderr)

    def test_assertions_survive_optimized_python(self):
        result = self.run_reference("```python\nassert False, 'negative control'\n```\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("AssertionError: negative control", result.stderr)


if __name__ == "__main__":
    unittest.main()
