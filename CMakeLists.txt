cmake_minimum_required(VERSION 3.25)

project(NoxML VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_GENERATOR MATCHES "Visual Studio")
    set(CMAKE_VS_GLOBALS "UseMultiToolTask=true" "EnforceProcessCountAcrossBuilds=true")
endif()
if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/MP>)
endif()

option(NOXML_BUILD_EXAMPLES         "Build standalone NoxML examples" ON)
option(NOXML_BUILD_TESTS            "Build standalone NoxML test suite (NoxMLTest)" ON)
option(NOXML_ENABLE_ONNX            "Enable optional ONNX Runtime inference backend" OFF)
option(NOXML_ENABLE_TRAINING_BRIDGE "Enable IPC training bridge (disable for shipping builds)" ON)
option(NOXML_ENABLE_AVX2            "Enable AVX2/FMA SIMD acceleration on x86_64" ON)

find_package(Threads REQUIRED)

# -----------------------------------------------------------------------------
# Core NoxML Static Library
# -----------------------------------------------------------------------------
set(NOXML_HEADERS
    include/NoxML/NoxML.h
    include/NoxML/NoxML_C.h
    include/NoxML/Types.h
    include/NoxML/Schema.h
    include/NoxML/Sensor.h
    include/NoxML/Actuator.h
    include/NoxML/Agent.h
    include/NoxML/Behavior.h
    include/NoxML/Inference.h
    include/NoxML/OnnxBackend.h
    include/NoxML/Environment.h
    include/NoxML/TrainingBridge.h
    include/NoxML/Recorder.h
)

set(NOXML_SOURCES
    src/Schema.cpp
    src/Sensor.cpp
    src/Actuator.cpp
    src/Environment.cpp
    src/Recorder.cpp
    src/CInterface.cpp
    src/Inference/NativeSimdBackend.cpp
    src/Inference/OnnxRuntimeBackend.cpp
)

if(NOXML_ENABLE_TRAINING_BRIDGE)
    list(APPEND NOXML_SOURCES
        src/Bridge/Protocol.h
        src/Bridge/TcpTransport.cpp
        src/Bridge/SharedMemTransport.cpp
        src/Bridge/TrainingBridge.cpp
    )
else()
    list(APPEND NOXML_SOURCES src/Bridge/NoTraining.cpp)
endif()

add_library(NoxML STATIC ${NOXML_HEADERS} ${NOXML_SOURCES})
add_library(NoxML::Core ALIAS NoxML)
add_library(NoxML::NoxML ALIAS NoxML)

target_include_directories(NoxML
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_compile_features(NoxML PUBLIC cxx_std_20)
target_link_libraries(NoxML PUBLIC Threads::Threads)
if(WIN32 AND NOXML_ENABLE_TRAINING_BRIDGE)
    target_link_libraries(NoxML PRIVATE ws2_32)
endif()

target_compile_definitions(NoxML
    PUBLIC
        $<$<BOOL:${NOXML_ENABLE_ONNX}>:NOXML_HAS_ONNX=1>
        $<$<BOOL:${NOXML_ENABLE_TRAINING_BRIDGE}>:NOXML_HAS_TRAINING_BRIDGE=1>
    PRIVATE
        $<$<BOOL:${WIN32}>:NOMINMAX>
        $<$<BOOL:${WIN32}>:WIN32_LEAN_AND_MEAN>
)

if(NOXML_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i.86")
    if(MSVC)
        target_compile_options(NoxML PRIVATE /arch:AVX2)
    else()
        target_compile_options(NoxML PRIVATE -mavx2 -mfma)
    endif()
    target_compile_definitions(NoxML PRIVATE NOXML_USE_AVX2=1)
endif()

if(MSVC)
    target_compile_options(NoxML PRIVATE /W4)
else()
    target_compile_options(NoxML PRIVATE -Wall -Wextra -Wpedantic)
endif()

# -----------------------------------------------------------------------------
# Examples
# -----------------------------------------------------------------------------
if(NOXML_BUILD_EXAMPLES)
    add_executable(CartPole examples/CartPole/main.cpp)
    target_link_libraries(CartPole PRIVATE NoxML::NoxML)
    if(MSVC)
        target_compile_options(CartPole PRIVATE /W4)
    else()
        target_compile_options(CartPole PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()

# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------
if(NOXML_BUILD_TESTS)
    enable_testing()
    add_executable(NoxMLTest tests/NoxMLTest.cpp)
    target_link_libraries(NoxMLTest PRIVATE NoxML::NoxML)
    if(MSVC)
        target_compile_options(NoxMLTest PRIVATE /W4)
    else()
        target_compile_options(NoxMLTest PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME NoxMLTest COMMAND NoxMLTest)
endif()
