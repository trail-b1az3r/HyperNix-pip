# CMake generated Testfile for 
# Source directory: /home/rayla/HyperNix-pip/native/ggml-hnx
# Build directory: /home/rayla/HyperNix-pip/native/ggml-hnx/build-selftest
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(hnx_selftest "/home/rayla/HyperNix-pip/native/ggml-hnx/build-selftest/hnx_selftest")
set_tests_properties(hnx_selftest PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "/home/rayla/HyperNix-pip/native/ggml-hnx/build-selftest/hnx_selftest" _BACKTRACE_TRIPLES "/home/rayla/HyperNix-pip/native/ggml-hnx/CMakeLists.txt;75;add_test;/home/rayla/HyperNix-pip/native/ggml-hnx/CMakeLists.txt;0;")
add_test(hnx_vectors "/usr/bin/cmake" "-DPYTHON=/usr/bin/python3.15" "-DGEN=/home/rayla/HyperNix-pip/native/ggml-hnx/tools/gen_vectors.py" "-DSELFTEST=/home/rayla/HyperNix-pip/native/ggml-hnx/build-selftest/hnx_selftest" "-DWORKDIR=/home/rayla/HyperNix-pip/native/ggml-hnx/build-selftest" "-P" "/home/rayla/HyperNix-pip/native/ggml-hnx/cmake/run_vectors.cmake")
set_tests_properties(hnx_vectors PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "/home/rayla/HyperNix-pip/native/ggml-hnx/build-selftest/hnx_selftest" _BACKTRACE_TRIPLES "/home/rayla/HyperNix-pip/native/ggml-hnx/CMakeLists.txt;83;add_test;/home/rayla/HyperNix-pip/native/ggml-hnx/CMakeLists.txt;0;")
