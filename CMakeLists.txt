cmake_minimum_required(VERSION 3.20)
project(AetherRuntime VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(aether_core STATIC
    Sources/AetherCore/src/quantization.cpp
    Sources/AetherCore/src/kv_cache.cpp
    Sources/AetherCore/src/scheduler.cpp
    Sources/AetherCore/src/model_loader.cpp
    Sources/AetherCore/src/tokenizer.cpp
    Sources/AetherCore/src/grammar.cpp
    Sources/AetherCore/src/speculative.cpp
    Sources/AetherCore/src/engine.cpp
    Sources/AetherCore/src/c_api.cpp
)

target_include_directories(aether_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/Sources/AetherCore/include
)

target_compile_options(aether_core
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

enable_testing()

add_executable(aether_core_tests
    Tests/AetherCoreTests/test_main.cpp
)

target_link_libraries(aether_core_tests PRIVATE aether_core)
target_compile_options(aether_core_tests PRIVATE -Wall -Wextra -Wpedantic)

add_test(NAME AetherCoreSuite COMMAND aether_core_tests)
