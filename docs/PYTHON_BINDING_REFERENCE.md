# Python dense binding reference

The `pyneuronet` extension exposes dense networks and float matrices. This reference
covers the binding at master `a40b27d`; C++ features outside the table are not
Python APIs. See the [binding implementation](../src/python_bindings/pyneuronet.cpp)
and [dense declarations](../src/neural_network/neuronet.h) for argument types.

## Matrix

| Call | Behavior |
| --- | --- |
| `Matrix(rows, cols)` | Construct a float matrix. Use nonnegative dimensions. |
| `Matrix(nested_rows)` | Copy a rectangular nested sequence into float storage. |
| `rows()`, `cols()` | Return dimensions. |
| `get(row, col)`, `set(row, col, value)` | Read or write one zero-based element. |
| `to_list()` | Return a copied nested list. Editing it does not edit the matrix. |

Validate rectangular rows and index bounds in Python before calling the extension.
The nested-sequence constructor takes its width from the first row and indexes
subsequent rows without checking their lengths. The element access wrappers also
index directly; Python-style IndexError protection is not supplied by the binding.
Use finite, representable float values for numerical workflows.

For nested iterables, materialize each row and check its length before passing
the rows to the binding. This also catches an empty first row followed by data.

```python
import pyneuronet as nn

def matrix_from_rows(rows):
    rows = [list(row) for row in rows]
    if rows and any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Matrix rows must all have the same length")
    return nn.Matrix(rows)


rectangular = matrix_from_rows([[1.25, -2.0, 3.5], [4.0, 0.0, -5.5]])
assert (rectangular.rows(), rectangular.cols()) == (2, 3)
assert rectangular.to_list() == [[1.25, -2.0, 3.5], [4.0, 0.0, -5.5]]

for ragged in ([[1.0], [2.0, 3.0]], [[1.0, 2.0], [3.0]], [[], [1.0]]):
    try:
        matrix_from_rows(ragged)
    except ValueError:
        pass
    else:
        raise AssertionError("Matrix construction accepted ragged rows")
```

Check coordinates before both reads and writes. The example accepts integer
indices, including objects that implement Python's integer index protocol.
Negative coordinates raise `IndexError` because Matrix uses zero-based indexing
without wraparound.

```python
from operator import index

import pyneuronet as nn


def checked_coordinates(matrix, row, col):
    row, col = index(row), index(col)
    if not (0 <= row < matrix.rows() and 0 <= col < matrix.cols()):
        raise IndexError("Matrix coordinate out of range")
    return row, col


def get_checked(matrix, row, col):
    return matrix.get(*checked_coordinates(matrix, row, col))


def set_checked(matrix, row, col, value):
    row, col = checked_coordinates(matrix, row, col)
    matrix.set(row, col, value)


indexed = nn.Matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
assert get_checked(indexed, 0, 0) == 1.0
assert get_checked(indexed, 1, 2) == 6.0
set_checked(indexed, 1, 2, -7.0)
assert get_checked(indexed, 1, 2) == -7.0
expected = [[1.0, 2.0, 3.0], [4.0, 5.0, -7.0]]

for row, col in [(-1, 0), (0, -1), (2, 0), (0, 3)]:
    try:
        get_checked(indexed, row, col)
    except IndexError:
        pass
    else:
        raise AssertionError("Read accepted an out-of-range coordinate")

    try:
        set_checked(indexed, row, col, 99.0)
    except IndexError:
        pass
    else:
        raise AssertionError("Write accepted an out-of-range coordinate")

assert indexed.to_list() == expected
```

```python
import pyneuronet as nn

matrix = nn.Matrix([[1.0, 2.0], [3.0, 4.0]])
assert (matrix.rows(), matrix.cols()) == (2, 2)
assert matrix.get(1, 0) == 3.0
matrix.set(0, 1, -5.0)
copy = matrix.to_list()
copy[0][0] = 99.0
assert matrix.get(0, 0) == 1.0
assert matrix.to_list() == [[1.0, -5.0], [3.0, 4.0]]
linear = getattr(nn.ActivationFunctionType, "None")
network = nn.NeuroNet(1)
network.set_input_size(2)
assert network.resize_layer(0, 1)
network.set_activation_function(0, linear)
assert network.get_layer_count() == 1
assert network.get_input_size() == 2
```

`None` is a Python keyword: use `getattr` for that enum member. The other exposed
members are ReLU, LeakyReLU, ELU, Softmax, Sigmoid, Tanh and Swish. Exposure alone
does not qualify every activation/loss gradient combination.

## Dense network

Arguments are positional: these bindings do not declare named `py::arg` parameters.
The names below describe argument order, not supported keyword spellings.

| Call | Corresponding C++ operation |
| --- | --- |
| `NeuroNet()`, `NeuroNet(layer_count)` | Default or layer-count constructor. |
| `resize_neuro_net(layer_count)` | `ResizeNeuroNet` |
| `set_input_size(feature_count)` | `SetInputSize` |
| `resize_layer(layer_index, neuron_count)` | `ResizeLayer`; inspect its boolean result. |
| `get_layer_count()`, `get_input_size()` | `getLayerCount`, `GetInputSize` |
| `set_activation_function(layer_index, activation)` | Select the layer activation. |
| `set_input(matrix)` | `SetInput`; inspect its boolean result. |
| `get_output()` | Compute the current prediction and return it as an independent Matrix. |
| `train(inputs, targets, learning_rate, epochs)` | `Train`; inputs/targets are sequences of Matrix samples. |
| `save_model(filename)` | Save the dense model. |
| `NeuroNet.load_model(filename)` | Static loader returning a network. |

Configure layer count, input size, layer widths and activations before training.
The dense training declaration specifies 1×N input samples and corresponding
1×M targets, positive learning rate and epochs. Follow the actual
[training implementation](../src/neural_network/neuronet.cpp) for validation and
update semantics. C++ invalid_argument/runtime_error exceptions ordinarily map
through pybind11 to ValueError/RuntimeError; boolean rejection results still need
checking. Model loading has relative-path restrictions; use disposable relative
filenames for examples.

## Handle rejected calls

A rejected input returns `False`; check it before requesting a prediction.
The following continues the two-feature network above and uses rectangular,
in-bounds matrices. The argument checks below raise `ValueError` before any training updates. Check the exception type rather than depending on message text.

```python
assert not network.set_input(nn.Matrix([[1.0]]))  # Wrong feature count.
assert not network.set_input(nn.Matrix([[1.0, 2.0], [3.0, 4.0]]))  # Two rows.
assert not nn.NeuroNet().set_input(nn.Matrix([[1.0, 2.0]]))  # No layers.

training_inputs = [nn.Matrix([[0.25, -0.75]])]
training_targets = [nn.Matrix([[0.5]])]
for inputs, targets, rate, epochs in [
    ([], training_targets, 0.1, 1),
    (training_inputs, [], 0.1, 1),
    (training_inputs, training_targets * 2, 0.1, 1),
    (training_inputs, training_targets, 0.0, 1),
    (training_inputs, training_targets, 0.1, 0),
]:
    try:
        network.train(inputs, targets, rate, epochs)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid training arguments were accepted")

# Supply a valid sample again before inference after a rejected call.
assert network.set_input(training_inputs[0])
```

### A failed training call can leave updates applied

Training validates each sample's shape as it reaches that sample. A shape error
raises `RuntimeError`, and updates from earlier samples remain applied. If you need
to avoid partial updates from shape errors, validate all input and target shapes
against the configured network before calling `train`.

This separate linear network uses a zero input to isolate the bias. The first
target is one unit above its starting prediction, so a learning rate of 0.25
increases that prediction by 0.25 before the second input is rejected.

```python
import math

partial = nn.NeuroNet(1)
partial.set_input_size(2)
assert partial.resize_layer(0, 1)
partial.set_activation_function(0, linear)

zero = nn.Matrix([[0.0, 0.0]])
assert partial.set_input(zero)
initial = partial.get_output().get(0, 0)
assert math.isfinite(initial)
target_matrix = nn.Matrix([[initial + 1.0]])
wrong_width = nn.Matrix([[0.0]])

try:
    partial.train([zero, wrong_width], [target_matrix, target_matrix], 0.25, 1)
except RuntimeError:
    pass
else:
    raise AssertionError("Training accepted an input with the wrong width")

assert partial.set_input(zero)
updated = partial.get_output().get(0, 0)
assert math.isclose(updated, initial + 0.25, rel_tol=0.0, abs_tol=1e-5), (initial, updated)
```

### Check all sample shapes before training

Use the configured input width and final layer width to check every sample before
calling `train`. Here the same network takes two features and produces one output.
The check validates the shape of existing Matrix samples. Check that nested lists
are rectangular before constructing those matrices.

```python
def check_sample_shapes(samples, width, name):
    for index, sample in enumerate(samples):
        if (sample.rows(), sample.cols()) != (1, width):
            raise ValueError(f"{name} sample {index} must have shape 1 × {width}")


def train_checked(inputs, targets):
    check_sample_shapes(inputs, partial.get_input_size(), "Input")
    check_sample_shapes(targets, 1, "Target")
    partial.train(inputs, targets, 0.25, 1)


valid_target = nn.Matrix([[updated + 1.0]])
for inputs, targets in [
    ([zero, wrong_width], [valid_target, valid_target]),
    ([zero, nn.Matrix([[0.0, 0.0], [0.0, 0.0]])], [valid_target, valid_target]),
    ([zero, zero], [valid_target, nn.Matrix([[0.0, 0.0]])]),
    ([zero, zero], [valid_target, nn.Matrix([[0.0], [0.0]])]),
]:
    try:
        train_checked(inputs, targets)
    except ValueError:
        pass
    else:
        raise AssertionError("Shape check accepted a malformed sample")

    input_accepted = partial.set_input(zero)
    assert input_accepted
    assert partial.get_output().get(0, 0) == updated

train_checked([zero], [valid_target])
input_accepted = partial.set_input(zero)
assert input_accepted
assert math.isclose(partial.get_output().get(0, 0), updated + 0.25,
                    rel_tol=0.0, abs_tol=1e-5)
```

## Train a single sample

This tiny linear example checks the training call and error reduction. A nonzero input
exercises both weight updates and the bias update. The target is one unit above the initial prediction, so
the check does not depend on a particular random initialization or seed API.
Keep the first output Matrix to see that it retains its prediction after training
and another forward pass.
For a linear prediction `w·x + b` and half squared error, one update changes
the residual by the factor `1 - learning_rate * (1 + x·x)`: the weight
contribution is `x·x` and the bias contribution is one. With `x = [0.5, -1]`
and rate 0.1, five updates leave `0.775 ** 5` of the initial residual. Check that recurrence with float tolerance as well as error reduction.
The measured objective here is half squared error for one scalar output; this does
not qualify other activation/loss combinations or generalization quality.

```python
import math

sample = nn.Matrix([[0.5, -1.0]])
assert network.set_input(sample)
first_output = network.get_output()
before = first_output.get(0, 0)
assert math.isfinite(before)
target = before + 1.0
initial_error = 0.5 * (before - target) ** 2
network.train([sample], [nn.Matrix([[target]])], 0.1, 5)
assert network.set_input(sample)
after = network.get_output().get(0, 0)
assert math.isfinite(after)
final_error = 0.5 * (after - target) ** 2
assert final_error < initial_error, (initial_error, final_error)
expected_after = target + (before - target) * (1.0 - 0.1 * (1.0 + 0.5 ** 2 + (-1.0) ** 2)) ** 5
assert math.isclose(after, expected_after, rel_tol=1e-5, abs_tol=1e-5), (after, expected_after)
assert first_output.get(0, 0) == before, "Earlier prediction changed"
```

The next example saves this trained network and checks its predictions after load.

## Save and reload predictions

This continues the trained one-layer example above. Model JSON
stores parameters with finite precision, so compare predictions with a tolerance.
The temporary working directory permits a disposable relative model filename and
restores the caller's directory even if a check fails.

```python
import math
import os
import tempfile
from pathlib import Path

# Three affine-independent inputs distinguish both weights and the bias.
# The zero input catches coupled parameter changes hidden by the other two.
samples = [nn.Matrix([[0.25, -0.75]]), nn.Matrix([[-1.0, 0.5]]),
           nn.Matrix([[0.0, 0.0]])]
predictions = []
for sample in samples:
    assert network.set_input(sample)
    predictions.append(network.get_output().get(0, 0))

previous_directory = Path.cwd()
with tempfile.TemporaryDirectory() as directory:
    try:
        os.chdir(directory)
        assert network.save_model("dense.json")
        restored = nn.NeuroNet.load_model("dense.json")
        assert restored.get_layer_count() == network.get_layer_count()
        assert restored.get_input_size() == network.get_input_size()
        loaded_predictions = []
        for sample, expected in zip(samples, predictions):
            assert restored.set_input(sample)
            output = restored.get_output()
            assert (output.rows(), output.cols()) == (1, 1)
            actual = output.get(0, 0)
            assert math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-5)
            loaded_predictions.append(actual)

        # Resume training on the loaded parameters with nonzero features.
        features = (0.5, -1.0)
        resume_sample = nn.Matrix([list(features)])
        assert restored.set_input(resume_sample)
        resumed_before = restored.get_output().get(0, 0)
        resumed_target = resumed_before - 1.0
        rate, epochs = 0.2, 3
        restored.train([resume_sample], [nn.Matrix([[resumed_target]])], rate, epochs)

        # Each weight delta equals its training feature times the bias delta.
        scale = 1.0 + sum(feature ** 2 for feature in features)
        residual = resumed_before - resumed_target
        bias_delta = residual * ((1.0 - rate * scale) ** epochs - 1.0) / scale
        for sample, loaded in zip(samples, loaded_predictions):
            dot = sum(feature * sample.get(0, col)
                      for col, feature in enumerate(features))
            expected = loaded + bias_delta * (1.0 + dot)
            assert restored.set_input(sample)
            actual = restored.get_output().get(0, 0)
            assert math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-5)
    finally:
        os.chdir(previous_directory)
```

This checks same-build serialization and inference on three affine-independent
inputs. After three additional training steps it checks those inputs again
against the analytical weight and bias changes. The zero input isolates the
bias. The two nonzero inputs distinguish the two weight changes. The continuation
check covers a single linear sample in the same build.

### Check weight, bias, and activation in a fresh Python process

Use a separate one-neuron model with a weight of 2 and a bias of −1.
In linear mode, training once at input 1 with learning rate 1 changes the
weight by the prediction error (target minus prediction). Choosing the
initial bias plus 2 as the target sets the weight to 2. A second step at
input 0 sets the bias to −1 without changing the weight. After switching
to Sigmoid, inputs 0 and 1 should give predictions near 0.269 and 0.731.
Reload the file in a fresh interpreter using the same extension build
and check both predictions.

```python
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pyneuronet as nn

model = nn.NeuroNet(1)
model.set_input_size(1)
assert model.resize_layer(0, 1)
model.set_activation_function(0, getattr(nn.ActivationFunctionType, "None"))
zero_input = nn.Matrix([[0.0]])
one_input = nn.Matrix([[1.0]])
assert model.set_input(zero_input)
initial_bias = model.get_output().get(0, 0)

model.train([one_input], [nn.Matrix([[initial_bias + 2.0]])], 1.0, 1)
model.train([zero_input], [nn.Matrix([[-1.0]])], 1.0, 1)
for sample, expected_logit in ((zero_input, -1.0), (one_input, 1.0)):
    assert model.set_input(sample)
    logit = model.get_output().get(0, 0)
    assert math.isclose(logit, expected_logit, rel_tol=0.0, abs_tol=1e-6)

model.set_activation_function(0, nn.ActivationFunctionType.Sigmoid)
expected = [1.0 / (1.0 + math.exp(-logit)) for logit in (-1.0, 1.0)]
for sample, value in zip((zero_input, one_input), expected):
    assert model.set_input(sample)
    assert math.isclose(model.get_output().get(0, 0), value, rel_tol=0.0, abs_tol=1e-6)

check_saved_model = """
import math
import sys
from pathlib import Path

extension = Path(sys.argv[1])
# Build trees and extracted archives may be outside Python's site directories.
if str(extension.parent) not in sys.path:
    sys.path.insert(0, str(extension.parent))
import pyneuronet as nn

assert Path(nn.__file__).resolve() == extension
restored = nn.NeuroNet.load_model("sigmoid.json")
for feature, expected in zip((0.0, 1.0), map(float, sys.argv[2:])):
    assert restored.set_input(nn.Matrix([[feature]]))
    prediction = restored.get_output()
    assert (prediction.rows(), prediction.cols()) == (1, 1)
    actual = prediction.get(0, 0)
    assert math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-6), (feature, actual, expected)
"""
extension = Path(nn.__file__).resolve()

previous_directory = Path.cwd()
with tempfile.TemporaryDirectory() as directory:
    try:
        os.chdir(directory)
        assert model.save_model("sigmoid.json")
    finally:
        os.chdir(previous_directory)
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", check_saved_model, str(extension), *map(str, expected)],
        cwd=directory,
        check=True,
    )
```

### Exchange a model between C++ and Python

Run `ctest --test-dir build -C Release -R "^pyneuronet_dense_exchange$" -V --no-tests=error`
after building both targets. The [C++ helper](../tests/dense_model_exchange.cpp)
saves a linear model with weights `[2, -1]` and bias `-0.5`. The
[Python test](../tests/test_dense_model_exchange.py) loads it, checks its
predictions and trains once on `[1, -0.5]` with target 0 and learning rate 0.25.
The prediction starts at 2, so this step changes the weights to `[1.5, -0.75]`
and the bias to `-1`.

Python checks the updated predictions and saves the model. A fresh C++ process
loads that file and checks the same four outputs. The zero input isolates the
bias, the two basis vectors distinguish the weights, and the training input
now gives `0.875`.

The second case checks whether training after reload updates a hidden layer.
C++ saves two ReLU neurons and a linear output. At `x = 1.5`, the hidden
outputs are `[1, 0]` and the prediction is `2.5`. Python takes one step toward
`1.5` at a learning rate of `1/8`. Only the first hidden neuron is active,
so the second neuron and its output weight should stay unchanged.

| Component | Before the step | After the step |
| --- | --- | --- |
| First hidden output | `a = max(0, x − 0.5)` | `a = max(0, 0.625x − 0.75)` |
| Second hidden output | `b = max(0, −2x − 1)` | `b = max(0, −2x − 1)` |
| Prediction | `2a − b + 0.5` | `1.875a − b + 0.375` |

Python checks five inputs before and after the step. At `x = 1` the first
neuron switches off, while `x = −1` exercises the second neuron. After Python
saves the result, C++ checks both activations, all seven parameters and the
five predictions. These two cases use exact binary fractions and a matching
library and extension. Keep tolerance checks for general trained models.

The third case checks the final Softmax layer with a one-hot target. C++
saves a two-input, two-class model. For input `[x, y]`, the first logit
minus the second is `1.5x + 2y + 0.5`. At `[1, −1]` the classes tie.
Python trains once toward `[0, 1]` at rate `1/4`. The cross-entropy gradient
with respect to the logits is `probabilities − target = [0.5, −0.5]`.

| Parameter | Before the step | After the step |
| --- | --- | --- |
| Weights for x | [1, −0.5] | [0.875, −0.375] |
| Weights for y | [0.5, −1.5] | [0.625, −1.625] |
| Biases | [0.25, −0.25] | [0.125, −0.125] |

The updated gap is `1.25x + 2.25y + 0.25`. The second class now has
probability `1 / (1 + exp(−0.75)) ≈ 0.67918` at the training input.
Python checks both probabilities at four inputs before and after training.
C++ repeats the four checks after reload with the same absolute tolerance
of `1e-6`. It also checks the six parameters exactly because adding the
same offset to both biases would leave every probability unchanged.
This case covers a single row and a final Softmax layer.

### Load a dense model written by an earlier revision

This one-layer Sigmoid model was saved by the C++ library at
`a40b27d2d1fa35be7de7e1b1d68d69b44d58492f` with input size 2, output size 2,
row-major weights `[2, -1, 0.5, 3]`, and biases `[-1, 0.25]`.
The file has no format version field. Keep the fixture fixed so this example
checks a previously written model even if the current writer changes.

For input `[0, 0]`, the logits are the two biases. For `[1, -1]`,
the logits are `[0.5, -3.75]`. Both inputs check the output shape and
the Sigmoid of each independently calculated logit. Use a temporary working
directory because the loader requires a relative filename.

```python
import math
import os
import tempfile
from pathlib import Path

import pyneuronet as nn

saved_model = (
    '{"layers": [{"biases": {"data": [-1, 0.250000], "cols": 2, "rows": 1}, '
    '"activation_function": "Sigmoid", '
    '"weights": {"data": [2, -1, 0.500000, 3], "cols": 2, "rows": 2}, '
    '"layer_size": 2, "input_size": 2}], '
    '"layer_count": 1, "input_size": 2}'
)

previous_directory = Path.cwd()
with tempfile.TemporaryDirectory() as directory:
    try:
        os.chdir(directory)
        filename = Path("master_dense.json")
        filename.write_text(saved_model, encoding="utf-8")
        restored = nn.NeuroNet.load_model(str(filename))
    finally:
        os.chdir(previous_directory)

for features, logits in (
    ([0.0, 0.0], [-1.0, 0.25]),
    ([1.0, -1.0], [0.5, -3.75]),
):
    assert restored.set_input(nn.Matrix([features]))
    prediction = restored.get_output()
    assert (prediction.rows(), prediction.cols()) == (1, 2)
    for column, logit in enumerate(logits):
        expected_value = 1.0 / (1.0 + math.exp(-logit))
        actual_value = prediction.get(0, column)
        assert math.isclose(actual_value, expected_value, rel_tol=0.0, abs_tol=1e-6), (
            features, column, actual_value, expected_value
        )
```

### Read a two-layer model from before the JSON refactor

The C++ writer at `8125eabc579b560530f26186908477c65f79ccb2` saved the
following file with `save_model`. Both this writer and the one above report
project version `0.1.0`. Use their commit IDs to distinguish them because
neither file records a format version.

The first layer maps two inputs to three ReLU outputs. The second layer
computes `2h₁ − 3h₂ + 0.5h₃ − 1.25` with no activation. The table gives
the hidden values by hand and the predictions recorded from the C++ writer.

| Input | After ReLU | Prediction |
| --- | --- | ---: |
| `[0, 0]` | `[0.5, 0, 0]` | −0.25 |
| `[1, 0]` | `[1.5, 0, 1.5]` | 2.5 |
| `[0, 2]` | `[0, 1, 1.5]` | −3.5 |

```python
import os
import tempfile
from pathlib import Path

import pyneuronet as nn

legacy_model = (
    '{"layers": [{"biases": {"data": [0.500000, -1, -0.500000], "cols": 3, "rows": 1}, '
    '"activation_function": "ReLU", '
    '"weights": {"data": [1, -1, 2, -2, 1, 1], "cols": 3, "rows": 2}, '
    '"layer_size": 3, "input_size": 2}, '
    '{"biases": {"data": [-1.250000], "cols": 1, "rows": 1}, '
    '"activation_function": "None", '
    '"weights": {"data": [2, -3, 0.500000], "cols": 1, "rows": 3}, '
    '"layer_size": 1, "input_size": 3}], "layer_count": 2, "input_size": 2}'
)

previous_directory = Path.cwd()
with tempfile.TemporaryDirectory() as directory:
    try:
        os.chdir(directory)
        filename = Path("legacy.json")
        filename.write_text(legacy_model, encoding="utf-8")
        restored = nn.NeuroNet.load_model(str(filename))
    finally:
        os.chdir(previous_directory)

# All inputs, parameters and intermediate values here are exact binary fractions.
for features, expected in (
    ([0.0, 0.0], -0.25),
    ([1.0, 0.0], 2.5),
    ([0.0, 2.0], -3.5),
):
    assert restored.set_input(nn.Matrix([features]))
    prediction = restored.get_output()
    assert (prediction.rows(), prediction.cols()) == (1, 1)
    actual = prediction.get(0, 0)
    assert actual == expected, (features, actual, expected)
```

### Recover a Softmax model with a numeric activation

The [May 2025 writer](https://github.com/JacobBorden/Neuro-Net-DLL/blob/310d95ba597131e21374d13a642c60319675aff2/src/neural_network/neuronet.h#L28-L35)
also reports project version `0.1.0`. Its `save_model` stored the numeric
enum value `4.000000` for Softmax. The current reader expects the string
`"Softmax"` and rejects the original file. Verify the writer revision before
interpreting any numeric code. The mapping below applies only to this fixture.

Keep the original file and write a separate copy with the activation name.
The expected probabilities come from the original C++ model before reload.
That revision's own reader failed to parse the saved file. You can check
the predictions independently using logits `[1.5x − 0.5, −0.5x + 0.5]`.
The three inputs cover a win for each class and a tie.

```python
import json
import math
import os
import tempfile
from pathlib import Path

import pyneuronet as nn

numeric_model = (
    '{"layers": [{"biases": {"data": [-0.500000, 0.500000], "cols": 2.000000, '
    '"rows": 1.000000}, "activation_function": 4.000000, '
    '"weights": {"data": [1.500000, -0.500000], "cols": 2.000000, "rows": 1.000000}, '
    '"layer_size": 2.000000, "input_size": 1.000000}], '
    '"layer_count": 1.000000, "input_size": 1.000000}'
)

previous_directory = Path.cwd()
with tempfile.TemporaryDirectory() as directory:
    try:
        os.chdir(directory)
        original = Path("numeric.json")
        original.write_text(numeric_model, encoding="utf-8")
        try:
            nn.NeuroNet.load_model(str(original))
        except RuntimeError as error:
            if "activation_function" not in str(error):
                raise
        else:
            raise AssertionError("Expected the numeric activation to be rejected")

        model_data = json.loads(original.read_text(encoding="utf-8"))
        layer, = model_data["layers"]
        if layer["activation_function"] != 4:
            raise ValueError("Expected the historical Softmax code")
        layer["activation_function"] = "Softmax"
        converted = Path("softmax.json")
        converted.write_text(json.dumps(model_data), encoding="utf-8")
        restored = nn.NeuroNet.load_model(str(converted))
    finally:
        os.chdir(previous_directory)

for feature, expected in (
    (0.0, (0.2689414322, 0.7310585976)),
    (0.5, (0.5, 0.5)),
    (2.0, (0.9525741339, 0.04742587358)),
):
    assert restored.set_input(nn.Matrix([[feature]]))
    prediction = restored.get_output()
    assert (prediction.rows(), prediction.cols()) == (1, 2)
    for column, probability in enumerate(expected):
        actual = prediction.get(0, column)
        assert math.isclose(actual, probability, rel_tol=0.0, abs_tol=1e-6), (
            feature, column, actual, probability
        )
```

### Check activation support before moving a model to an older reader

The [May 30, 2026 writer](https://github.com/JacobBorden/Neuro-Net-DLL/commit/57da76135636a9d4fa8386cef8383c519d16af23)
added Swish. Its [immediate predecessor](https://github.com/JacobBorden/Neuro-Net-DLL/blob/f2d26964bf8044ae33e61a5dd5f4c0d0fa40e2ea/src/neural_network/neuronet.cpp#L293-L302)
also reports project version `0.1.0` and reads activation names, but rejects
this file with `Unknown activation function name: Swish`. It loads the ReLU
control saved by the same writer. Check the target reader's supported
activations before transferring a model. Renaming Swish to ReLU changes
predictions even when the weights and biases stay the same.

The two JSON files differ only in the activation name. The example reconstructs
the control from the frozen Swish file and checks both against the original
writer's predictions. For each input, compute `z = 2x − 0.5`. ReLU returns
`max(0, z)` and Swish returns `z / (1 + exp(−z))`.

```python
import math
import os
import tempfile
from pathlib import Path

import pyneuronet as nn

swish_model = (
    '{"layers": [{"biases": {"data": [-0.500000], "cols": 1, "rows": 1}, '
    '"activation_function": "Swish", '
    '"weights": {"data": [2], "cols": 1, "rows": 1}, '
    '"layer_size": 1, "input_size": 1}], "layer_count": 1, "input_size": 1}'
)
relu_control = swish_model.replace('"Swish"', '"ReLU"')

previous_directory = Path.cwd()
with tempfile.TemporaryDirectory() as directory:
    try:
        os.chdir(directory)
        for name, contents, expected in (
            ("Swish", swish_model, (-0.1896454394, 0.0, 1.761594057)),
            ("ReLU", relu_control, (0.0, 0.0, 2.0)),
        ):
            filename = Path(name + ".json")
            filename.write_text(contents, encoding="utf-8")
            model = nn.NeuroNet.load_model(str(filename))
            for feature, target in zip((-1.0, 0.25, 1.25), expected):
                assert model.set_input(nn.Matrix([[feature]]))
                prediction = model.get_output()
                assert (prediction.rows(), prediction.cols()) == (1, 1)
                actual = prediction.get(0, 0)
                assert math.isclose(actual, target, rel_tol=0.0, abs_tol=1e-6), (
                    name, feature, actual, target
                )
    finally:
        os.chdir(previous_directory)
```

These checks cover only the files and reader revisions identified above.
Other writer and reader combinations and binary extensions built for
other interpreters require separate compatibility evidence.

### Preserve vocabulary settings when resaving a dense model

The C++ writer at `d9238ae6df19a896ef8fb320b475471c0ef64d52` saved this
linear model twice, before and after loading a vocabulary with a maximum
sequence length of 3. Both files have three inputs. Only the second carries
the length setting. Keep the original vocabulary file alongside the model.
The model JSON omits the token mappings, and the Python binding accepts
numeric matrices only.

The example checks the bias and each weight independently before and after
resaving. The values are exact binary fractions. Inspect the saved JSON as
well, since the numeric predictions alone cannot detect a lost length setting.

```python
import json
import os
import tempfile
from pathlib import Path

import pyneuronet as nn

# The two C++ files differ only by the optional member between these parts.
layers = (
    '{"layers": [{"biases": {"data": [-0.250000], "cols": 1, "rows": 1}, '
    '"activation_function": "None", '
    '"weights": {"data": [2, -1, 0.500000], "cols": 1, "rows": 3}, '
    '"layer_size": 1, "input_size": 3}], '
)
config = '"vocabulary_config": {"max_sequence_length": 3}, '
sizes = '"layer_count": 1, "input_size": 3}'


def check_linear_model(model):
    assert model.get_input_size() == 3 and model.get_layer_count() == 1
    for row, expected in [([0, 0, 0], -0.25), ([1, 0, 0], 1.75),
                          ([0, 1, 0], -1.25), ([0, 0, 1], 0.25)]:
        assert model.set_input(nn.Matrix([row]))
        output = model.get_output()
        assert (output.rows(), output.cols()) == (1, 1)
        assert output.get(0, 0) == expected


previous_directory = Path.cwd()
with tempfile.TemporaryDirectory() as directory:
    try:
        os.chdir(directory)
        for name, member in [("plain.json", ""), ("configured.json", config)]:
            Path(name).write_text(layers + member + sizes, encoding="utf-8")
            model = nn.NeuroNet.load_model(name)
            check_linear_model(model)
            copy = "python-" + name
            assert model.save_model(copy)
            saved = json.loads(Path(copy).read_text(encoding="utf-8"))
            if member:
                assert saved["vocabulary_config"] == {"max_sequence_length": 3}
            else:
                assert "vocabulary_config" not in saved
            check_linear_model(nn.NeuroNet.load_model(copy))
    finally:
        os.chdir(previous_directory)
```

## Run the examples from a staged Linux install

From the repository root, configure a fresh Release build with the Python
interpreter you will use to run the examples. Set a relative install destination
for the extension so it lands in `python/` under the temporary prefix.

```sh
(
    set -eu
    python=$(command -v python3.11)
    stage=$(mktemp -d)
    trap 'rm -rf -- "$stage"' EXIT
    cmake -S . -B "$stage/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DPYTHON_EXECUTABLE="$python" -DNEURONET_PYTHON_INSTALL_DIR:PATH=python
    cmake --build "$stage/build" --parallel 4
    cmake --install "$stage/build" --prefix "$stage/install"
    OMP_NUM_THREADS=1 PYNEURONET_BUILD_DIR="$stage/install/python" \
        "$python" -I -S -O tests/test_python_reference.py docs/PYTHON_BINDING_REFERENCE.md
    version="$(sed -n 's/^CMAKE_PROJECT_VERSION:[^=]*=//p' "$stage/build/CMakeCache.txt")"
    cmake -S tests/installed_consumer -B "$stage/consumer" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DNEURONET_PREFIX="$stage/install" \
        -DNEURONET_EXPECTED_VERSION="$version" \
        -DPYNEURONET_DIR="$stage/install/python" -DPYTHON_EXECUTABLE="$python"
    cmake --build "$stage/consumer"
    OMP_NUM_THREADS=1 ctest --test-dir "$stage/consumer" --output-on-failure --no-tests=error
)
```

`PYNEURONET_BUILD_DIR` tells the reference runner where to find the extension.
Here it points to the staged install. The runner verifies the imported module's
path and executes the training and reload examples against that installation.

The [separate CMake project](../tests/installed_consumer/CMakeLists.txt) looks
for NeuroNet under the specified prefix. It checks that CMake rejects an older
request (0.0.1) even without `EXACT`, then requires the exact version from the
producer's build cache. It builds the C++ helper by linking
only `NeuroNet::neuronet`, then runs the [model exchange](#exchange-a-model-between-c-and-python)
with the installed extension. CI runs this consumer against staged installs on
Linux and Windows, plus the extracted TGZ and DEB payloads on Linux.

On Windows the default extension directory is `Lib/site-packages` under
the install prefix. CI checks both this layout and the explicit `python`
override in separate prefixes. If an older build cached an unintended
`/Lib/site-packages` destination, reconfigure with
`cmake -S . -B build -U NEURONET_PYTHON_INSTALL_DIR` before installing.
Keep the cache entry if you set a custom destination intentionally.

## What the Linux archive checks cover

Linux CI omits the `NEURONET_PYTHON_INSTALL_DIR` override above to exercise
the default layout used by the release workflow. It runs the examples from
a staged install, then builds a TGZ with CPack and extracts it into a separate
empty directory. The second run looks under the archive's top-level directory
for the interpreter's relative `platlib` path (for example,
`lib64/python3.11/site-packages`). A missing extension there fails the check
even when the build tree and staged install both contain working copies.

CI also requires CPack to produce exactly one Debian package. It checks
the `Package` field against `neuronet`, the version against the CMake project
version and the architecture against `dpkg --print-architecture`. It reports
any declared dependencies and uses `dpkg-deb --extract` to unpack the payload
into a new directory. The examples must run from the extension under
`usr/<platlib>` inside that directory.

The Linux job then installs the same DEB as an unprivileged user under a
temporary root with a private dpkg database. On Ubuntu, a copy of the runner's
package status and file lists lets dpkg check declared dependencies against
the build host. CI checks the installed state, version and architecture.

For this installed DEB, the example runner uses `--site-root` to mirror the
interpreter's ordered `site.getsitepackages()` directories under the temporary
root. The first `pyneuronet` it finds must be a native extension in
`usr/<platlib>`. Here `PYNEURONET_BUILD_DIR` specifies the expected location
without adding it to the search path. This catches an install directory that
agrees with CMake but lies outside Python's standard site directories.

CI then runs the examples again with Python's own site initialization. It
copies the interpreter under the installed `usr` prefix and links the host
standard library there, excluding `site-packages` and `dist-packages`. The
copy starts with `-I -B -O`, so it ignores `PYTHONPATH` and user sites but
processes system sites. The runner checks both Python prefixes and requires
the extension in `usr/<platlib>` to win on the unchanged startup path.
The other Linux checks use `-I -S` to disable site initialization.

CI removes the temporary interpreter and links, purges `neuronet` and checks
that the package record and all files under the temporary `usr` are gone.
The startup check still uses the build host's runtime libraries. Dependency
resolution on a fresh machine requires separate clean DEB and RPM tests.

## Limits

This binding exposes no seed setter, direct weight/bias access, loss selector,
mini-batch/validation configuration, optimizer selection, or train/eval mode.
Reproducibility cannot be inferred from calling a seed API in another library.
CNN, RNN, LSTM, transformer, genetic algorithm, vocabulary and shared Matrix
package interfaces are not exported here. There is no promise of pickle support,
a stable extension ABI, or compatibility across Python interpreter versions.

Build the extension for the interpreter that will import it. A successful import
from a build tree does not establish staged-install or release-package support.
This reference describes the current dense API; it does not add bindings or close
the broader M2/M4 training, packaging and platform acceptance gates.

The `pyneuronet_reference` CTest executes the Python examples above against the
matching build-tree extension, with assertions enabled even under Python `-O`.
