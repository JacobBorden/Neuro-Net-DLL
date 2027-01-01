#include "neural_network/neuronet.h"

#include <cmath>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

/** Write a hidden ReLU pair with distinct positive and negative input regions. */
static int write_relu_model() {
    NeuroNet::NeuroNet model;
    model.SetInputSize(1);
    model.ResizeNeuroNet(2);
    if (!model.ResizeLayer(0, 2) || !model.ResizeLayer(1, 1)) {
        std::cerr << "Could not create the two-layer model\n";
        return 1;
    }
    model.getLayer(0).SetActivationFunction(NeuroNet::ActivationFunctionType::ReLU);
    model.getLayer(1).SetActivationFunction(NeuroNet::ActivationFunctionType::None);
    if (!model.set_all_weights_flat({1, -2, 2, -1}) ||
        !model.set_all_biases_flat({-0.5f, -1, 0.5f}) || !model.save_model("cpp.json")) {
        std::cerr << "Could not write the fixed ReLU model\n";
        return 1;
    }
    return 0;
}

/** Check both layers independently, including the neuron inactive during training. */
static int verify_relu_model() {
    auto model = NeuroNet::NeuroNet::load_model("python.json");
    if (model.GetInputSize() != 1 || model.getLayerCount() != 2 ||
        model.getLayer(0).LayerSize() != 2 || model.getLayer(1).LayerSize() != 1 ||
        model.getLayer(0).get_activation_type() != NeuroNet::ActivationFunctionType::ReLU ||
        model.getLayer(1).get_activation_type() != NeuroNet::ActivationFunctionType::None) {
        std::cerr << "Unexpected ReLU model layout\n";
        return 1;
    }
    // The active hidden weight changes by -2 * 1.5 / 8 and its bias by -2 / 8.
    // The output weight on that neuron and the output bias each decrease by 1/8.
    if (model.get_all_weights_flat() != std::vector<float>{0.625f, -2, 1.875f, -1} ||
        model.get_all_biases_flat() != std::vector<float>{-0.75f, -1, 0.375f}) {
        std::cerr << "Unexpected ReLU model parameters after Python training\n";
        return 1;
    }
    const float probes[][2] = {{-1, -0.625f}, {0, 0.375f}, {1, 0.375f},
                               {1.5f, 0.7265625f}, {2, 1.3125f}};
    for (const auto& [x, expected] : probes) {
        Matrix::Matrix<float> input(1, 1);
        input[0][0] = x;
        if (!model.SetInput(input)) {
            std::cerr << "Reloaded ReLU model rejected the input\n";
            return 1;
        }
        auto output = model.GetOutput();
        if (output.rows() != 1 || output.cols() != 1 || output[0][0] != expected) {
            std::cerr << "Expected ReLU model output " << expected << " at " << x << '\n';
            return 1;
        }
    }
    return 0;
}

/** Write a two-class model whose logits tie at the training input [1, -1]. */
static int write_softmax_model() {
    NeuroNet::NeuroNet model;
    model.SetInputSize(2);
    model.ResizeNeuroNet(1);
    if (!model.ResizeLayer(0, 2)) {
        std::cerr << "Could not create the Softmax layer\n";
        return 1;
    }
    model.getLayer(0).SetActivationFunction(NeuroNet::ActivationFunctionType::Softmax);
    if (!model.set_all_weights_flat({1, -0.5f, 0.5f, -1.5f}) ||
        !model.set_all_biases_flat({0.25f, -0.25f}) || !model.save_model("cpp.json")) {
        std::cerr << "Could not write the Softmax model\n";
        return 1;
    }
    return 0;
}

/** Check the exact update as well as probabilities, which hide common logit shifts. */
static int verify_softmax_model() {
    auto model = NeuroNet::NeuroNet::load_model("python.json");
    if (model.GetInputSize() != 2 || model.getLayerCount() != 1 ||
        model.getLayer(0).LayerSize() != 2 ||
        model.getLayer(0).get_activation_type() != NeuroNet::ActivationFunctionType::Softmax) {
        std::cerr << "Unexpected Softmax model layout\n";
        return 1;
    }
    if (model.get_all_weights_flat() != std::vector<float>{0.875f, -0.375f, 0.625f, -1.625f} ||
        model.get_all_biases_flat() != std::vector<float>{0.125f, -0.125f}) {
        std::cerr << "Unexpected Softmax parameters after Python training\n";
        return 1;
    }
    // The last column is the first logit minus the second after the update.
    const float probes[][3] = {{0, 0, 0.25f}, {1, 0, 1.5f}, {0, -1, -2}, {1, -1, -0.75f}};
    for (const auto& [x, y, gap] : probes) {
        Matrix::Matrix<float> input(1, 2);
        input[0][0] = x;
        input[0][1] = y;
        if (!model.SetInput(input)) {
            std::cerr << "Reloaded Softmax model rejected the input\n";
            return 1;
        }
        auto output = model.GetOutput();
        const double first = 1.0 / (1.0 + std::exp(-static_cast<double>(gap)));
        if (output.rows() != 1 || output.cols() != 2 ||
            !(std::abs(output[0][0] - first) <= 1e-6 &&
              std::abs(output[0][1] - (1.0 - first)) <= 1e-6)) {
            std::cerr << "Unexpected Softmax probabilities at (" << x << ", " << y << ")\n";
            return 1;
        }
    }
    return 0;
}

/** Write the starting model or check the model returned by Python in a fresh process. */
int main(int argc, char** argv) try {
    const std::string mode = argc == 2 ? argv[1] : "";
    if (mode == "write-softmax") {
        return write_softmax_model();
    }
    if (mode == "verify-softmax") {
        return verify_softmax_model();
    }
    if (mode == "write-relu") {
        return write_relu_model();
    }
    if (mode == "verify-relu") {
        return verify_relu_model();
    }
    if (mode == "write") {
        NeuroNet::NeuroNet model;
        model.SetInputSize(2);
        model.ResizeNeuroNet(1);
        if (!model.ResizeLayer(0, 1)) {
            std::cerr << "Could not create the linear layer\n";
            return 1;
        }
        model.getLayer(0).SetActivationFunction(NeuroNet::ActivationFunctionType::None);
        if (!model.set_all_weights_flat({2.0f, -1.0f}) ||
            !model.set_all_biases_flat({-0.5f}) || !model.save_model("cpp.json")) {
            std::cerr << "Could not write the fixed C++ model\n";
            return 1;
        }
        return 0;
    }
    if (mode != "verify") {
        std::cerr << "Expected write or verify with optional -relu or -softmax suffix\n";
        return 1;
    }

    auto model = NeuroNet::NeuroNet::load_model("python.json");
    if (model.GetInputSize() != 2 || model.getLayerCount() != 1) {
        std::cerr << "Unexpected model dimensions\n";
        return 1;
    }
    // The origin and both basis vectors isolate the bias and each weight.
    // All values and intermediate results are exactly representable as floats.
    const float probes[][3] = {{0, 0, -1}, {1, 0, 0.5f}, {0, 1, -1.75f}, {1, -0.5f, 0.875f}};
    for (const auto& [x, y, expected] : probes) {
        Matrix::Matrix<float> input(1, 2);
        input[0][0] = x;
        input[0][1] = y;
        if (!model.SetInput(input)) {
            std::cerr << "Reloaded model rejected the input\n";
            return 1;
        }
        auto output = model.GetOutput();
        if (output.rows() != 1 || output.cols() != 1 || output[0][0] != expected) {
            std::cerr << "Expected a single output of " << expected << " at ("
                      << x << ", " << y << ") after Python training\n";
            return 1;
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
