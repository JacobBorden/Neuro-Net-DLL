cmake_minimum_required(VERSION 3.15)
project(NeuroNetConsumer LANGUAGES CXX)

# Take the expected version from the producer, independently of the install.
if(NOT NEURONET_EXPECTED_VERSION MATCHES "^[0-9]+[.][0-9]+[.][0-9]+$")
    message(FATAL_ERROR "Pass the producer's major.minor.patch as NEURONET_EXPECTED_VERSION")
endif()

# Only search this install, even if the host already has NeuroNet.
unset(NeuroNet_DIR CACHE)
set(search_paths PATHS "${NEURONET_PREFIX}" PATH_SUFFIXES lib64/cmake/NeuroNet NO_DEFAULT_PATH)

# A lower request without EXACT would succeed under AnyNewerVersion.
find_package(NeuroNet 0.0.1 QUIET CONFIG ${search_paths})
if(NeuroNet_FOUND)
    message(FATAL_ERROR "NeuroNet ${NeuroNet_VERSION} unexpectedly accepted 0.0.1")
endif()
find_package(NeuroNet ${NEURONET_EXPECTED_VERSION} EXACT CONFIG REQUIRED ${search_paths})
message(STATUS "Verified NeuroNet ${NeuroNet_VERSION} at ${NeuroNet_CONFIG}")

add_executable(exchange ../dense_model_exchange.cpp)
target_link_libraries(exchange PRIVATE NeuroNet::neuronet)

file(GLOB extensions "${PYNEURONET_DIR}/pyneuronet*.so" "${PYNEURONET_DIR}/pyneuronet*.pyd")
list(LENGTH extensions count)
if(NOT count EQUAL 1)
    message(FATAL_ERROR "Expected one installed pyneuronet extension in ${PYNEURONET_DIR}")
endif()

enable_testing()
add_test(NAME installed_dense_exchange
    COMMAND "${PYTHON_EXECUTABLE}" -I -S "${CMAKE_CURRENT_SOURCE_DIR}/../test_dense_model_exchange.py")
set_tests_properties(installed_dense_exchange PROPERTIES ENVIRONMENT
    "NEURONET_EXCHANGE_HELPER=$<TARGET_FILE:exchange>;PYNEURONET_EXTENSION=${extensions}")
