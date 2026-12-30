cmake_minimum_required(VERSION 3.16)
project(ONNXim LANGUAGES CXX)

find_package(Boost REQUIRED COMPONENTS program_options)
find_package(nlohmann_json REQUIRED)
find_package(spdlog REQUIRED)
find_package(Protobuf REQUIRED)
find_package(ONNX REQUIRED)

file(GLOB_RECURSE sources CONFIGURE_DEPENDS src/*.cc)
add_executable(Simulator ${sources})
set_target_properties(Simulator PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
target_compile_features(Simulator PRIVATE cxx_std_20)
target_link_libraries(Simulator PRIVATE Boost::program_options nlohmann_json::nlohmann_json
                                       spdlog::spdlog onnx_proto)
