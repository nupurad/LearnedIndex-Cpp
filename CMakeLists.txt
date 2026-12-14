# =============================================================================
# LearnedIndex — C++17 port of the Recursive Model Index (Kraska et al. 2018)
#
# Targets produced by this file:
#   learnedindex              static library with every index implementation
#   LearnedIndex::learnedindex  namespaced alias (same name used after install)
#   li_bench                  benchmark executable (bench/benchmark.cpp)
#   learnedindex_tests        GoogleTest suite, registered with CTest
# =============================================================================

# 3.21 is the first release that understands CMakePresets.json schema v3 and
# defines PROJECT_IS_TOP_LEVEL, both of which this build relies on.
cmake_minimum_required(VERSION 3.21)

project(LearnedIndex
  VERSION 0.5.0
  DESCRIPTION "Recursive Model Index (learned index) vs. B+tree, std::map and binary search"
  LANGUAGES C CXX)  # C: the C API example/test is compiled as plain C11

# -----------------------------------------------------------------------------
# Project-wide language settings
# -----------------------------------------------------------------------------
# Every target (including GoogleTest) is compiled as strict ISO C++17.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# -std=c++17 instead of -std=gnu++17: no GNU extensions, so the code stays
# portable to other toolchains (Clang, Android NDK, MSVC).
set(CMAKE_CXX_EXTENSIONS OFF)
# Emit compile_commands.json for clangd / clang-tidy / IDEs.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default to an optimised build when the user gives no build type, because the
# main purpose of this project is to measure performance.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# -----------------------------------------------------------------------------
# User-facing options
# -----------------------------------------------------------------------------
# Tests and benchmarks are on by default only when this is the top-level
# project; a parent project that pulls us in with add_subdirectory() gets just
# the library.
option(LEARNEDINDEX_BUILD_TESTS      "Build the GoogleTest unit tests"      ${PROJECT_IS_TOP_LEVEL})
option(LEARNEDINDEX_BUILD_BENCHMARKS "Build the li_bench benchmark program" ${PROJECT_IS_TOP_LEVEL})
option(LEARNEDINDEX_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(LEARNEDINDEX_BUILD_C_API "Build the liblearnedindex_c shared library (C API)" ON)
# SIMD selection is compile-time (see include/learnedindex/detail/simd.h):
#   AArch64 -> NEON, always (it is part of the baseline ARMv8-A ISA)
#   x86-64  -> AVX2 if LEARNEDINDEX_ENABLE_AVX2=ON, otherwise scalar
option(LEARNEDINDEX_ENABLE_AVX2
  "x86-64: compile the AVX2 kernels (-mavx2). The binary then requires an AVX2 CPU" OFF)
option(LEARNEDINDEX_FORCE_SCALAR
  "Disable all SIMD intrinsics (portable scalar kernels), for A/B measurements" OFF)
# Sanitizers for every target (library, tests, benchmark):
#   ""                  none (default)
#   "address,undefined" ASan + UBSan: out-of-bounds, use-after-free, UB
#   "thread"            TSan: data races (relevant from Phase 4 onwards)
set(LEARNEDINDEX_SANITIZE "" CACHE STRING "Sanitizers to enable (-fsanitize=...)")

# Helper function that applies the project's warning flags to a target.
include(cmake/CompilerWarnings.cmake)
# Standard install directory variables (CMAKE_INSTALL_INCLUDEDIR, ...). Needed
# before the library target because its include path refers to them.
include(GNUInstallDirs)

# Sanitizers are applied globally (compile + link) so that the library, the
# tests and GoogleTest itself are all instrumented consistently.
if(LEARNEDINDEX_SANITIZE)
  if(MSVC)
    message(FATAL_ERROR "LEARNEDINDEX_SANITIZE is only supported with GCC/Clang")
  endif()
  add_compile_options(-fsanitize=${LEARNEDINDEX_SANITIZE} -fno-omit-frame-pointer
                      -fno-sanitize-recover=all)
  add_link_options(-fsanitize=${LEARNEDINDEX_SANITIZE})
endif()

# -----------------------------------------------------------------------------
# Core library
# -----------------------------------------------------------------------------
add_library(learnedindex STATIC
  src/fdlibm.cpp
  src/java_random.cpp
  src/data_generator.cpp
  src/linear_regression.cpp
  src/two_layer_neural_net.cpp
  src/btree_index.cpp
  src/rmi.cpp
  src/splus_tree.cpp
  src/quantized_router.cpp
  src/fast_rmi.cpp
  src/sys/cpu.cpp
  src/sys/huge_pages.cpp
  src/sys/perf_counters.cpp
  src/sys/mapped_file.cpp
  src/crc32c.cpp
  src/deployed_index.cpp
)
add_library(LearnedIndex::learnedindex ALIAS learnedindex)

# Public headers live in include/learnedindex/. While building we use the
# source tree; after `cmake --install` consumers use <prefix>/include.
target_include_directories(learnedindex PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

# Propagate the C++17 requirement to anything that links the library.
target_compile_features(learnedindex PUBLIC cxx_std_17)

# Position-independent code lets the static library be linked into a shared
# object later (for example a JNI .so on Android).
set_target_properties(learnedindex PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Floating-point reproducibility: forbid the compiler from fusing a*b+c into a
# single FMA instruction. AArch64 compilers do that by default, and the fused
# result rounds differently, which would make trained models (and therefore
# error bounds) differ between x86 and ARM builds. This is PUBLIC because the
# lookup code is inline in the headers and is compiled into consumers too.
target_compile_options(learnedindex PUBLIC
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)

learnedindex_set_warnings(learnedindex)

# Android (bionic) declares CPU_SET / sched_getcpu only with _GNU_SOURCE,
# which glibc-based compilers predefine for C++ but the NDK may not.
if(ANDROID)
  target_compile_definitions(learnedindex PRIVATE _GNU_SOURCE)
endif()

# SIMD configuration. PUBLIC because the kernels are inline in the headers,
# so every consumer must compile them with the same definitions and flags.
if(LEARNEDINDEX_FORCE_SCALAR)
  target_compile_definitions(learnedindex PUBLIC LEARNEDINDEX_FORCE_SCALAR)
endif()
if(LEARNEDINDEX_ENABLE_AVX2)
  if(MSVC)
    target_compile_options(learnedindex PUBLIC /arch:AVX2)
  else()
    target_compile_options(learnedindex PUBLIC -mavx2)
  endif()
endif()

# -----------------------------------------------------------------------------
# C API: liblearnedindex_c (shared)
# -----------------------------------------------------------------------------
# A shared library exporting ONLY the extern "C" li_* functions:
#   * hidden visibility by default (+ VISIBILITY_INLINES_HIDDEN),
#   * a linker version script (ELF) / exported-symbols list (Mach-O) that
#     makes every non-li_* symbol local, including the STL instantiations
#     the static library pulls in,
#   * SONAME versioning (liblearnedindex_c.so.0 -> .so.0.5.0).
if(LEARNEDINDEX_BUILD_C_API)
  add_library(learnedindex_c SHARED src/c_api.cpp)
  add_library(LearnedIndex::learnedindex_c ALIAS learnedindex_c)
  target_link_libraries(learnedindex_c PRIVATE learnedindex)
  target_include_directories(learnedindex_c PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
  target_compile_definitions(learnedindex_c PRIVATE LEARNEDINDEX_C_BUILDING)
  set_target_properties(learnedindex_c PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
  if(APPLE)
    target_link_options(learnedindex_c PRIVATE
      "LINKER:-exported_symbols_list,${PROJECT_SOURCE_DIR}/cmake/learnedindex_c.exp")
  elseif(UNIX)
    target_link_options(learnedindex_c PRIVATE
      "LINKER:--version-script=${PROJECT_SOURCE_DIR}/cmake/learnedindex_c.map")
    if(NOT LEARNEDINDEX_SANITIZE)
      # Every symbol must resolve at link time: no surprises at dlopen().
      # (Skipped with sanitizers: their runtimes are linked into executables.)
      target_link_options(learnedindex_c PRIVATE "LINKER:--no-undefined")
    endif()
  endif()
  learnedindex_set_warnings(learnedindex_c)
endif()

# -----------------------------------------------------------------------------
# Benchmark executable
# -----------------------------------------------------------------------------
if(LEARNEDINDEX_BUILD_BENCHMARKS)
  add_executable(li_bench bench/benchmark.cpp)
  target_link_libraries(li_bench PRIVATE LearnedIndex::learnedindex)
  # Bake build information into the binary so every benchmark report says
  # exactly how it was produced.
  target_compile_definitions(li_bench PRIVATE
    LEARNEDINDEX_BUILD_TYPE="$<CONFIG>"
    LEARNEDINDEX_SYSTEM_PROCESSOR="${CMAKE_SYSTEM_PROCESSOR}")
  learnedindex_set_warnings(li_bench)
  # Shipped in release packages, so the benchmark can be run on a target
  # device (for example an Android phone) without building from source.
  install(TARGETS li_bench RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------
if(LEARNEDINDEX_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)

  if(LEARNEDINDEX_BUILD_C_API)
    # The C example doubles as an end-to-end test, compiled as strict C11.
    add_executable(li_c_example examples/c_api_example.c)
    set_target_properties(li_c_example PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    target_link_libraries(li_c_example PRIVATE LearnedIndex::learnedindex_c)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(li_c_example PRIVATE -Wall -Wextra -Wpedantic
        $<$<BOOL:${LEARNEDINDEX_WARNINGS_AS_ERRORS}>:-Werror>)
    endif()
    add_test(NAME c_api_example
             COMMAND li_c_example ${CMAKE_CURRENT_BINARY_DIR}/c_api_example.lim)

    # Only the li_* API may be exported from the shared library (ELF only).
    if(UNIX AND NOT APPLE AND CMAKE_NM)
      add_test(NAME c_api_exports_only_li_symbols
               COMMAND ${CMAKE_COMMAND} -DNM=${CMAKE_NM} -DLIB=$<TARGET_FILE:learnedindex_c>
                       -P ${PROJECT_SOURCE_DIR}/cmake/CheckExports.cmake)
    endif()
  endif()
endif()

# -----------------------------------------------------------------------------
# Install + package export, so other CMake projects can do
#   find_package(LearnedIndex) ; target_link_libraries(app LearnedIndex::learnedindex)
# -----------------------------------------------------------------------------
include(CMakePackageConfigHelpers)

set(learnedindex_install_targets learnedindex)
if(LEARNEDINDEX_BUILD_C_API)
  list(APPEND learnedindex_install_targets learnedindex_c)
endif()
install(TARGETS ${learnedindex_install_targets}
  EXPORT LearnedIndexTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/learnedindex DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/LearnedIndex)
install(EXPORT LearnedIndexTargets
  NAMESPACE LearnedIndex::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LearnedIndex)

configure_package_config_file(cmake/LearnedIndexConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/LearnedIndexConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LearnedIndex)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/LearnedIndexConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/LearnedIndexConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/LearnedIndexConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LearnedIndex)
