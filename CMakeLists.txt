cmake_minimum_required(VERSION 3.15)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
project(neuronet VERSION 0.1.0)

include(CTest)
include(FetchContent)
option(NEURONET_BUILD_PYTHON "Build and install the pyneuronet extension" ON)

include_directories(src)

# Enable PIC for pybind11 shared library
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(NEURONET_SOURCES
    src/neural_network/neuronet.cpp
    src/neural_network/rnn_layer.cpp
    src/neural_network/lstm_layer.cpp
    src/neural_network/conv2d_layer.cpp
    src/optimization/genetic_algorithm.cpp
    src/optimization/neural_pathfinder.cpp
    src/utilities/json/json.cpp
    src/utilities/timer.cpp
    src/utilities/vocabulary.cpp
    src/utilities/logger.cpp
    src/utilities/dataset_loader.cpp
    src/transformer/attention.cpp
    src/transformer/embedding.cpp
    src/transformer/multi_head_attention.cpp
    src/transformer/positional_encoding.cpp
    src/transformer/transformer_encoder_layer.cpp
    src/transformer/transformer_decoder_layer.cpp
    src/transformer/transformer_encoder_decoder_model.cpp
    src/transformer/transformer_ffn.cpp
    src/transformer/transformer_model.cpp
    src/math/extended_matrix_ops.cpp
    src/math/gaussian_distribution.cpp
    src/math/least_squares.cpp
    src/classifier/naive_bayes.cpp
)

add_library(neuronet STATIC ${NEURONET_SOURCES})
target_compile_features(neuronet PUBLIC cxx_std_17)

find_package(OpenMP)
# MSVC's classic OpenMP runtime rejects the project's size_t induction
# variables (C3016). Keep OpenMP optional there until those loops are migrated
# to a signed canonical form; GCC/Clang retain the existing parallel build.
set(NEURONET_WITH_OPENMP OFF)
if(OpenMP_CXX_FOUND AND NOT MSVC)
    set(NEURONET_WITH_OPENMP ON)
    target_link_libraries(neuronet PUBLIC OpenMP::OpenMP_CXX)
endif()

# Embed the configured compiler options in benchmark output so runs from
# different build configurations can be compared without guessing their flags.
configure_file(examples/benchmark_build_info.h.in
    ${CMAKE_CURRENT_BINARY_DIR}/benchmark_build_info.h @ONLY)

if(NEURONET_BUILD_PYTHON)
    FetchContent_Declare(
      pybind11
      GIT_REPOSITORY https://github.com/pybind/pybind11.git
      GIT_TAG        v2.11.1
    )
    FetchContent_MakeAvailable(pybind11)

    # FindPython exports an interpreter target from pybind11's directory.
    # Classic discovery uses PYTHON_EXECUTABLE. Resolve this before GoogleTest
    # can discover a different Python for its own scripts.
    if(TARGET Python::Interpreter)
        get_target_property(_binding_python Python::Interpreter IMPORTED_LOCATION)
    elseif(TARGET Python3::Interpreter)
        get_target_property(_binding_python Python3::Interpreter IMPORTED_LOCATION)
    else()
        set(_binding_python "${PYTHON_EXECUTABLE}")
    endif()
    if(NOT _binding_python)
        message(FATAL_ERROR "Could not identify the Python interpreter selected by pybind11")
    endif()
    set(NEURONET_PYTHON_EXECUTABLE "${_binding_python}" CACHE INTERNAL
        "Interpreter for pyneuronet tests and installation")

    pybind11_add_module(pyneuronet src/python_bindings/pyneuronet.cpp)
    target_link_libraries(pyneuronet PRIVATE neuronet)
else()
    unset(NEURONET_PYTHON_EXECUTABLE CACHE)
endif()

if(BUILD_TESTING)
    # Google Test
    FetchContent_Declare(
      googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    )
    # For Windows: Prevent overriding the parent project's compiler/linker settings
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    # Keep instrumentation confined to the executable that reports benchmark timings.
    # Header-only matrix operations are compiled by matrix_benchmarks itself; the
    # separately compiled neural-network and GA operations require this companion
    # library to make their ENABLE_BENCHMARKING blocks available as well.
    add_library(neuronet_benchmarks STATIC ${NEURONET_SOURCES})
    target_compile_definitions(neuronet_benchmarks PRIVATE ENABLE_BENCHMARKING)

    if(NEURONET_WITH_OPENMP)
        target_link_libraries(neuronet_benchmarks PUBLIC OpenMP::OpenMP_CXX)
    endif()

    # Register Python tests after pybind11 selects the extension's interpreter.
    add_subdirectory(tests)
endif()

# Example executables
add_executable(BasicUsageExport examples/basic_usage_export.cpp)
target_link_libraries(BasicUsageExport PRIVATE neuronet)

add_executable(BenchmarkAStar examples/benchmark_astar.cpp)
target_link_libraries(BenchmarkAStar PRIVATE neuronet)
target_include_directories(BenchmarkAStar PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(BenchmarkAStar PRIVATE NEURONET_BUILD_CONFIG="$<CONFIG>")

add_executable(TransformerUsage examples/transformer_usage.cpp)
target_link_libraries(TransformerUsage PRIVATE neuronet)

# --- INSTALL & PACKAGING ---

include(GNUInstallDirs)

# Install library
install(TARGETS neuronet
    EXPORT NeuroNetTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/neuronet"
)

include(CMakePackageConfigHelpers)
set(NEURONET_CONFIG_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/NeuroNet")
configure_package_config_file(cmake/NeuroNetConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/NeuroNetConfig.cmake"
    INSTALL_DESTINATION "${NEURONET_CONFIG_DIR}"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/NeuroNetConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY ExactVersion
)
install(EXPORT NeuroNetTargets
    NAMESPACE NeuroNet::
    DESTINATION "${NEURONET_CONFIG_DIR}"
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/NeuroNetConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/NeuroNetConfigVersion.cmake"
    DESTINATION "${NEURONET_CONFIG_DIR}"
)

if(NEURONET_BUILD_PYTHON AND NOT DEFINED NEURONET_PYTHON_INSTALL_DIR)
    execute_process(
        # Windows sysconfig returns a leading backslash. Normalize it before
        # stripping the root so the cached PATH remains relative to --prefix.
        COMMAND "${NEURONET_PYTHON_EXECUTABLE}" -I -S -c
            "import pathlib, sysconfig; print(pathlib.Path(sysconfig.get_path('platlib', vars={'base':'','platbase':''})).as_posix().lstrip('/'))"
        OUTPUT_VARIABLE NEURONET_DETECTED_PYTHON_INSTALL_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )

    if(NEURONET_DETECTED_PYTHON_INSTALL_DIR)
        set(NEURONET_PYTHON_INSTALL_DIR "${NEURONET_DETECTED_PYTHON_INSTALL_DIR}")
    elseif(DEFINED Python3_SITEARCH)
        set(NEURONET_PYTHON_INSTALL_DIR "${Python3_SITEARCH}")
    elseif(DEFINED Python_SITEARCH)
        set(NEURONET_PYTHON_INSTALL_DIR "${Python_SITEARCH}")
    else()
        set(NEURONET_PYTHON_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}")
    endif()

    if(IS_ABSOLUTE "${NEURONET_PYTHON_INSTALL_DIR}")
        file(RELATIVE_PATH NEURONET_PYTHON_INSTALL_DIR "${CMAKE_INSTALL_PREFIX}" "${NEURONET_PYTHON_INSTALL_DIR}")
    endif()

    if(NOT NEURONET_PYTHON_INSTALL_DIR OR NEURONET_PYTHON_INSTALL_DIR MATCHES "^\\.\\.")
        set(NEURONET_PYTHON_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}")
    endif()
endif()
if(NEURONET_BUILD_PYTHON)
    set(NEURONET_PYTHON_INSTALL_DIR "${NEURONET_PYTHON_INSTALL_DIR}" CACHE PATH "Install destination for the pyneuronet Python extension")

    install(TARGETS pyneuronet
        LIBRARY DESTINATION ${NEURONET_PYTHON_INSTALL_DIR}
    )
endif()

# Install public headers
install(DIRECTORY src/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/neuronet
    FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
)

# Packaging settings must be defined before including CPack.
set(CPACK_PROJECT_NAME ${PROJECT_NAME})
set(CPACK_PROJECT_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_NAME "neuronet")
set(CPACK_PACKAGE_VENDOR "NeuroNet Contributors")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "C++ Neural Network and Transformer Library")
set(CPACK_PACKAGE_VERSION_MAJOR "${PROJECT_VERSION_MAJOR}")
set(CPACK_PACKAGE_VERSION_MINOR "${PROJECT_VERSION_MINOR}")
set(CPACK_PACKAGE_VERSION_PATCH "${PROJECT_VERSION_PATCH}")
set(CPACK_PACKAGE_CONTACT "Jacob N Borden <amenra.beats@gmail.com>")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
set(CPACK_GENERATOR "DEB;RPM;TGZ")
set(CPACK_DEBIAN_PACKAGE_DEPENDS "")
set(CPACK_RPM_PACKAGE_LICENSE "MIT")

include(CPack)
