include(GoogleTest)

# Define the test executable
add_executable(runTests
    test_neuronet.cpp
    test_rnn_layer.cpp
    test_lstm_layer.cpp
    test_conv2d_layer.cpp
    test_genetic_algorithm.cpp
    test_json.cpp
    test_vocabulary.cpp
    test_transformer_model.cpp
    test_transformer_encoder_decoder.cpp
    test_gaussian_distribution.cpp
    test_least_squares.cpp
    test_naive_bayes.cpp
    test_extended_matrix_ops.cpp
    test_matrix_multiplication.cpp
    test_timer.cpp
    test_neural_pathfinder.cpp
    test_dataset_loader.cpp
    test_logger.cpp
)

# Link libraries
target_link_libraries(runTests PRIVATE neuronet GTest::gtest_main)

add_executable(matrix_benchmarks test_benchmarks.cpp)
target_link_libraries(matrix_benchmarks PRIVATE neuronet_benchmarks)
target_compile_definitions(matrix_benchmarks PRIVATE ENABLE_BENCHMARKING)
target_compile_definitions(matrix_benchmarks PRIVATE NEURONET_BUILD_CONFIG="$<CONFIG>")
target_include_directories(matrix_benchmarks PRIVATE ${CMAKE_BINARY_DIR})

# Discover and add tests
gtest_discover_tests(runTests)

if(NEURONET_BUILD_PYTHON)
    add_executable(dense_model_exchange dense_model_exchange.cpp)
    target_link_libraries(dense_model_exchange PRIVATE neuronet)
    add_test(
        NAME pyneuronet_dense_exchange
        COMMAND "${NEURONET_PYTHON_EXECUTABLE}" -I -S ${CMAKE_CURRENT_SOURCE_DIR}/test_dense_model_exchange.py
    )
    set_tests_properties(pyneuronet_dense_exchange PROPERTIES ENVIRONMENT
        "NEURONET_EXCHANGE_HELPER=$<TARGET_FILE:dense_model_exchange>;PYNEURONET_EXTENSION=$<TARGET_FILE:pyneuronet>"
    )
    add_test(
        NAME doxygen_namespace_links
        COMMAND "${NEURONET_PYTHON_EXECUTABLE}" -B ${CMAKE_CURRENT_SOURCE_DIR}/test_doxygen_artifact.py
    )
    add_test(
        NAME pyneuronet_python
        COMMAND "${NEURONET_PYTHON_EXECUTABLE}" -I -S ${CMAKE_CURRENT_SOURCE_DIR}/test_pyneuronet.py
    )
    set_tests_properties(pyneuronet_python PROPERTIES ENVIRONMENT
        "PYNEURONET_EXTENSION=$<TARGET_FILE:pyneuronet>"
    )
    add_test(
        NAME pyneuronet_reference
        COMMAND "${NEURONET_PYTHON_EXECUTABLE}" ${CMAKE_CURRENT_SOURCE_DIR}/test_python_reference.py
                ${PROJECT_SOURCE_DIR}/docs/PYTHON_BINDING_REFERENCE.md
    )
    add_test(
        NAME pyneuronet_reference_runner
        COMMAND "${NEURONET_PYTHON_EXECUTABLE}" ${CMAKE_CURRENT_SOURCE_DIR}/test_python_reference_runner.py
    )
    set_tests_properties(
        pyneuronet_reference pyneuronet_reference_runner
        PROPERTIES ENVIRONMENT "PYNEURONET_BUILD_DIR=$<TARGET_FILE_DIR:pyneuronet>"
    )
endif()

# Add test_matrix.cpp
target_sources(runTests PRIVATE test_matrix.cpp)
