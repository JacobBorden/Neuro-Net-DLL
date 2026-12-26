"""Exchange a fixed linear model between the native library and its Python binding."""
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class DenseModelExchange(unittest.TestCase):
    def test_train_and_return_to_cpp(self):
        helper = os.environ["NEURONET_EXCHANGE_HELPER"]
        spec = spec_from_file_location("pyneuronet", os.environ["PYNEURONET_EXTENSION"])
        nn = module_from_spec(spec)
        spec.loader.exec_module(nn)

        # Restore the caller's directory before cleaning up the relative model files.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(directory.name)
        subprocess.run([helper, "write"], check=True)
        model = nn.NeuroNet.load_model("cpp.json")
        self.assertEqual(model.get_input_size(), 2)
        self.assertEqual(model.get_layer_count(), 1)

        probes = [[0, 0], [1, 0], [0, 1], [1, -0.5]]

        def predictions():
            results = []
            for features in probes:
                self.assertTrue(model.set_input(nn.Matrix([features])))
                output = model.get_output()
                self.assertEqual((output.rows(), output.cols()), (1, 1))
                results.append(output.get(0, 0))
            return results

        self.assertEqual(predictions(), [-0.5, 1.5, -1.5, 2.0])
        # Residual 2 at [1, -0.5] and rate 1/4 give weight changes
        # [-0.5, 0.25] and bias change -0.5, all exact in binary.
        model.train([nn.Matrix([[1, -0.5]])], [nn.Matrix([[0]])], 0.25, 1)
        self.assertEqual(predictions(), [-1.0, 0.5, -1.75, 0.875])
        self.assertTrue(model.save_model("python.json"))
        subprocess.run([helper, "verify"], check=True)


if __name__ == "__main__":
    unittest.main()
