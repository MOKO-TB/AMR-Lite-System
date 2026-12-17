cmake_minimum_required(VERSION 3.20)
project(amr_cpp_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ONNXRUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "ONNX Runtime C++ SDK 根目录")

if(NOT EXISTS "${ONNXRUNTIME_DIR}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "未找到 onnxruntime_cxx_api.h，请先下载解压 ONNX Runtime C++ SDK 至: ${ONNXRUNTIME_DIR}")
endif()

add_executable(amr_infer
    src/amr_engine.cpp
    src/main.cpp
)

target_include_directories(amr_infer PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${ONNXRUNTIME_DIR}/include"
)

if(MSVC)
    target_compile_options(amr_infer PRIVATE /O2 /W4 /utf-8)
else()
    target_compile_options(amr_infer PRIVATE -O3 -Wall -Wextra)
endif()

if(WIN32)
    target_link_libraries(amr_infer PRIVATE "${ONNXRUNTIME_DIR}/lib/onnxruntime.lib")
    if(EXISTS "${ONNXRUNTIME_DIR}/lib/onnxruntime.dll")
        add_custom_command(TARGET amr_infer POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ONNXRUNTIME_DIR}/lib/onnxruntime.dll"
                "$<TARGET_FILE_DIR:amr_infer>/onnxruntime.dll"
            COMMENT "拷贝 onnxruntime.dll 至可执行文件目录"
        )
    endif()
    if(EXISTS "${ONNXRUNTIME_DIR}/lib/onnxruntime_providers_shared.dll")
        add_custom_command(TARGET amr_infer POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ONNXRUNTIME_DIR}/lib/onnxruntime_providers_shared.dll"
                "$<TARGET_FILE_DIR:amr_infer>/onnxruntime_providers_shared.dll"
            COMMENT "拷贝 onnxruntime_providers_shared.dll 至可执行文件目录"
        )
    endif()
else()
    target_link_libraries(amr_infer PRIVATE "${ONNXRUNTIME_DIR}/lib/libonnxruntime.so")
endif()
