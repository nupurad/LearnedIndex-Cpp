# =============================================================================
# Unit tests (GoogleTest + CTest)
# =============================================================================

# Prefer a GoogleTest that is already installed on the system (offline builds,
# distro packages). Otherwise download a pinned release with FetchContent.
find_package(GTest 1.11 QUIET CONFIG)

if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(googletest
    # Pinned release tarball + checksum, so every build uses identical sources.
    URL      https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  # Do not install GoogleTest along with our library.
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  # Windows only: link the C runtime the same way as our own targets.
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

add_executable(learnedindex_tests
  test_java_random.cpp
  test_data_generator.cpp
  test_linear_regression.cpp
  test_indexes.cpp
  test_rmi.cpp
  test_simd.cpp
  test_phase2.cpp
  test_sys.cpp
  test_model_file.cpp
  test_parallel.cpp
)
target_link_libraries(learnedindex_tests PRIVATE
  LearnedIndex::learnedindex
  GTest::gtest_main)
learnedindex_set_warnings(learnedindex_tests)

# The C API is tested through the real shared library (exported symbols only).
if(LEARNEDINDEX_BUILD_C_API)
  target_sources(learnedindex_tests PRIVATE test_c_api.cpp)
  target_link_libraries(learnedindex_tests PRIVATE LearnedIndex::learnedindex_c)
  target_compile_definitions(learnedindex_tests PRIVATE
    LEARNEDINDEX_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    LEARNEDINDEX_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    LEARNEDINDEX_VERSION_PATCH=${PROJECT_VERSION_PATCH})
endif()

# Register each TEST() with CTest individually, so `ctest` reports per-test
# pass/fail and `ctest -R <regex>` can run a subset. Discovery RUNS the test
# binary, which is impossible when cross-compiling (e.g. for Android) without
# an emulator; there the binary is built and run on the device instead
# (tools/android_run.sh).
if(CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  message(STATUS "Cross-compiling: tests are built but not registered with CTest")
else()
  include(GoogleTest)
  gtest_discover_tests(learnedindex_tests DISCOVERY_TIMEOUT 60)
endif()
