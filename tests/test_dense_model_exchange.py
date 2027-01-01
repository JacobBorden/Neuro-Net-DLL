"""Exchange fixed dense models between the native library and its Python binding."""
from importlib.util import module_from_spec, spec_from_file_location
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class DenseModelExchange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helper = os.environ["NEURONET_EXCHANGE_HELPER"]
        spec = spec_from_file_location("pyneuronet", os.environ["PYNEURONET_EXTENSION"])
        cls.nn = module_from_spec(spec)
        spec.loader.exec_module(cls.nn)

    def setUp(self):
        # Restore the caller's directory before cleaning up the relative model files.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(directory.name)

    def predictions(self, model, probes):
        results = []
        for features in probes:
            self.assertTrue(model.set_input(self.nn.Matrix([features])))
            output = model.get_output()
            self.assertEqual((output.rows(), output.cols()), (1, 1))
            results.append(output.get(0, 0))
        return results

    def test_train_and_return_to_cpp(self):
        nn = self.nn
        subprocess.run([self.helper, "write"], check=True)
        model = nn.NeuroNet.load_model("cpp.json")
        self.assertEqual(model.get_input_size(), 2)
        self.assertEqual(model.get_layer_count(), 1)
        probes = [[0, 0], [1, 0], [0, 1], [1, -0.5]]
        self.assertEqual(self.predictions(model, probes), [-0.5, 1.5, -1.5, 2.0])
        # Residual 2 at [1, -0.5] and rate 1/4 give weight changes
        # [-0.5, 0.25] and bias change -0.5, all exact in binary.
        model.train([nn.Matrix([[1, -0.5]])], [nn.Matrix([[0]])], 0.25, 1)
        self.assertEqual(self.predictions(model, probes), [-1.0, 0.5, -1.75, 0.875])
        self.assertTrue(model.save_model("python.json"))
        subprocess.run([self.helper, "verify"], check=True)

    def test_train_hidden_relu_and_return_to_cpp(self):
        nn = self.nn
        subprocess.run([self.helper, "write-relu"], check=True)
        model = nn.NeuroNet.load_model("cpp.json")
        self.assertEqual(model.get_input_size(), 1)
        self.assertEqual(model.get_layer_count(), 2)
        probes = [[-1], [0], [1], [1.5], [2]]
        self.assertEqual(self.predictions(model, probes), [-0.5, 0.5, 1.5, 2.5, 3.5])

        # At x=1.5 the hidden outputs are [1, 0]. Residual 1 gives hidden
        # gradients [2, 0] before the output weights change. The first ReLU
        # switches off at x=1 after the step, and the second still fires at -1.
        model.train([nn.Matrix([[1.5]])], [nn.Matrix([[1.5]])], 0.125, 1)
        self.assertEqual(self.predictions(model, probes),
                         [-0.625, 0.375, 0.375, 0.7265625, 1.3125])
        self.assertTrue(model.save_model("python.json"))
        subprocess.run([self.helper, "verify-relu"], check=True)

    def test_train_softmax_and_return_to_cpp(self):
        nn = self.nn
        subprocess.run([self.helper, "write-softmax"], check=True)
        model = nn.NeuroNet.load_model("cpp.json")
        self.assertEqual(model.get_input_size(), 2)
        self.assertEqual(model.get_layer_count(), 1)

        def check_probabilities(trained):
            for x, y in ((0, 0), (1, 0), (0, -1), (1, -1)):
                with self.subTest(x=x, y=y, trained=trained):
                    self.assertTrue(model.set_input(nn.Matrix([[x, y]])))
                    output = model.get_output()
                    self.assertEqual((output.rows(), output.cols()), (1, 2))
                    gap = 1.5 * x + 2 * y + 0.5
                    if trained:
                        gap -= 0.25 * (x - y + 1)
                    first = 1 / (1 + math.exp(-gap))
                    self.assertAlmostEqual(output.get(0, 0), first, delta=1e-6)
                    self.assertAlmostEqual(output.get(0, 1), 1 - first, delta=1e-6)

        # At the tie, p - target is [0.5, -0.5]. Each parameter changes by 1/8.
        check_probabilities(trained=False)
        model.train([nn.Matrix([[1, -1]])], [nn.Matrix([[0, 1]])], 0.25, 1)
        check_probabilities(trained=True)
        self.assertTrue(model.save_model("python.json"))
        subprocess.run([self.helper, "verify-softmax"], check=True)


if __name__ == "__main__":
    unittest.main()
