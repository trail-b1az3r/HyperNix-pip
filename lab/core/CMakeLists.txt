cmake_minimum_required(VERSION 3.20)
project(hnxlab_core VERSION 0.1.0 LANGUAGES CXX)

# HyperNix Lab's backend: everything that is not drawing. Engines (any
# llama.cpp, from a GitHub URL or a folder), the Hugging Face hub, the model
# library, llama-server runtimes, chats, assistants, datasets for retrieval,
# and the OpenAI-compatible gateway with API keys. The Rust/QML front end
# talks to it through include/hnxlab/lab_api.h.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CURL REQUIRED)
find_package(SQLite3 REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(nlohmann_json 3.10 REQUIRED)
find_package(Threads REQUIRED)

add_library(hnxlab_core STATIC
    src/util.cpp
    src/process.cpp
    src/http.cpp
    src/gguf.cpp
    src/store.cpp
    src/hardware.cpp
    src/engines.cpp
    src/hub.cpp
    src/library.cpp
    src/runtime.cpp
    src/rag.cpp
    src/mcp.cpp
    src/anthropic.cpp
    src/chat.cpp
    src/gateway.cpp
    src/lab.cpp
    src/lab_api.cpp
)
target_include_directories(hnxlab_core PUBLIC include PRIVATE src)
target_link_libraries(hnxlab_core PUBLIC CURL::libcurl SQLite::SQLite3 OpenSSL::Crypto
                      nlohmann_json::nlohmann_json Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(hnxlab_core PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

add_executable(hnxlab-cli tools/hnxlab_cli.cpp)
target_include_directories(hnxlab-cli PRIVATE src)
target_link_libraries(hnxlab-cli PRIVATE hnxlab_core)
install(TARGETS hnxlab-cli RUNTIME DESTINATION bin)

option(HNXLAB_TESTS "Build the core's tests" ON)
if(HNXLAB_TESTS)
    enable_testing()
    add_executable(hnxlab_tests tests/test_main.cpp)
    target_include_directories(hnxlab_tests PRIVATE src)
    target_link_libraries(hnxlab_tests PRIVATE hnxlab_core)
    add_test(NAME hnxlab_tests COMMAND hnxlab_tests)
endif()

install(TARGETS hnxlab_core ARCHIVE DESTINATION lib)
