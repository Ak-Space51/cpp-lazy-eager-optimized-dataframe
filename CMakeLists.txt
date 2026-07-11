cmake_minimum_required(VERSION 3.16)
project(DataFrameLib)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Arrow REQUIRED)
find_package(Parquet REQUIRED)

# ── Library target (always built) ─────────────────────────────────
add_library(dataframelib
    src/expression.cpp
    src/dag_node.cpp
    src/eager_dataframe.cpp
    src/lazy_dataframe.cpp
    src/query_optimizer.cpp
    src/io.cpp
)
target_include_directories(dataframelib PUBLIC include)

target_link_libraries(dataframelib PUBLIC
    Arrow::arrow_shared
    Parquet::parquet_shared
)

# # ── Tests (only when building standalone, NOT as subdirectory) ────
# if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
#     enable_testing()
#     include(FetchContent)
#     FetchContent_Declare(googletest
#         URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
#     )
#     FetchContent_MakeAvailable(googletest)

#     add_executable(test_expression tests/test_expression.cpp)
#     target_link_libraries(test_expression dataframelib GTest::gtest_main)

#     add_executable(test_eager tests/test_eager.cpp)
#     target_link_libraries(test_eager dataframelib GTest::gtest_main)

#     add_executable(test_lazy tests/test_lazy.cpp)
#     target_link_libraries(test_lazy dataframelib GTest::gtest_main)

#     add_executable(test_optimizer tests/test_optimizer.cpp)
#     target_link_libraries(test_optimizer dataframelib GTest::gtest_main)

#     include(GoogleTest)
#     gtest_discover_tests(test_expression)
#     gtest_discover_tests(test_eager)
#     gtest_discover_tests(test_lazy)
#     gtest_discover_tests(test_optimizer)
# endif()