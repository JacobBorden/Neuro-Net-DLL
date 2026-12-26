#include "neural_network/neuronet.h"

#include <exception>
#include <iostream>
#include <string>

/** Write the starting model or check the model returned by Python in a fresh process. */
int main(int argc, char** argv) try {
    const std::string mode = argc == 2 ? argv[1] : "";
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
        std::cerr << "Expected write or verify\n";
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
