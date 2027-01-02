from importlib.machinery import ExtensionFileLoader, PathFinder
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def load_binding():
    """Use CTest's exact binary, retaining build-directory lookup for direct runs."""
    target = os.environ.get("PYNEURONET_EXTENSION")
    if target is not None:
        spec = spec_from_file_location("pyneuronet", target)
    else:
        build = os.environ.get("PYNEURONET_BUILD_DIR", Path(__file__).resolve().parents[1] / "build")
        spec = PathFinder.find_spec("pyneuronet", [str(build)])
    if (spec is None or not isinstance(spec.loader, ExtensionFileLoader)
            or not Path(spec.origin).is_file()):
        raise ImportError("Expected a built pyneuronet extension")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pyneuronet = load_binding()


class TestPyNeuroNetImport(unittest.TestCase):
    def test_missing_or_non_native_target_rejects_fallback(self):
        binary = Path(pyneuronet.__file__)
        with tempfile.TemporaryDirectory() as directory:
            shadow = Path(directory) / "pyneuronet.py"
            shadow.write_text('raise RuntimeError("source substitute executed")', encoding="utf-8")
            for target in (Path(directory) / binary.name, shadow):
                with self.subTest(target=target):
                    env = dict(os.environ, PYNEURONET_EXTENSION=str(target),
                               PYTHONPATH=str(binary.parent), PYNEURONET_BUILD_DIR=str(binary.parent))
                    result = subprocess.run(
                        [sys.executable, __file__, "TestPyNeuroNetImport.test_import_and_doc"],
                        env=env, capture_output=True, text=True, timeout=30)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Expected a built pyneuronet extension", result.stderr)
                    self.assertNotIn("source substitute executed", result.stderr)

    def test_import_and_doc(self):
        self.assertTrue(hasattr(pyneuronet, 'NeuroNet'))
        self.assertTrue(hasattr(pyneuronet, 'Matrix'))
        self.assertTrue(hasattr(pyneuronet, 'ActivationFunctionType'))
        self.assertIsInstance(pyneuronet.NeuroNet.__doc__, str)
        self.assertTrue(pyneuronet.NeuroNet.__doc__.strip())
        self.assertIsInstance(pyneuronet.Matrix.__doc__, str)
        self.assertTrue(pyneuronet.Matrix.__doc__.strip())

class TestNeuroNetBindings(unittest.TestCase):
    def test_xor_training(self):
        nn = pyneuronet.NeuroNet(2)
        nn.set_input_size(2)
        nn.resize_layer(0, 3)
        nn.resize_layer(1, 1)

        nn.set_activation_function(0, pyneuronet.ActivationFunctionType.ReLU)
        nn.set_activation_function(1, getattr(pyneuronet.ActivationFunctionType, "None"))

        inputs = [
            pyneuronet.Matrix([[0.0, 0.0]]),
            pyneuronet.Matrix([[0.0, 1.0]]),
            pyneuronet.Matrix([[1.0, 0.0]]),
            pyneuronet.Matrix([[1.0, 1.0]]),
        ]

        targets = [
            pyneuronet.Matrix([[0.0]]),
            pyneuronet.Matrix([[1.0]]),
            pyneuronet.Matrix([[1.0]]),
            pyneuronet.Matrix([[0.0]]),
        ]

        nn.train(inputs, targets, 0.1, 100)

        nn.set_input(inputs[1])
        out = nn.get_output()
        self.assertEqual(out.rows(), 1)
        self.assertEqual(out.cols(), 1)
        self.assertTrue(out.get(0, 0) > 0.0)

if __name__ == '__main__':
    unittest.main()
