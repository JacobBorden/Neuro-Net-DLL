cmake_minimum_required(VERSION 3.15)
project(NeuroNetConsumer LANGUAGES CXX)

# Only search this install, even if the host already has NeuroNet.
unset(NeuroNet_DIR CACHE)
find_package(NeuroNet CONFIG REQUIRED PATHS "${NEURONET_PREFIX}"
    PATH_SUFFIXES lib64/cmake/NeuroNet NO_DEFAULT_PATH)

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
