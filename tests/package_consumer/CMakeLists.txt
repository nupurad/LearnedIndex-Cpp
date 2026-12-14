# =============================================================================
# package_consumer — a separate CMake project that uses an INSTALLED
# LearnedIndex exactly like a downstream user would:
#
#   cmake --install build --prefix /tmp/li-prefix
#   cmake -S tests/package_consumer -B /tmp/consumer -DCMAKE_PREFIX_PATH=/tmp/li-prefix
#   cmake --build /tmp/consumer && /tmp/consumer/consumer
#
# CI runs this to prove that the exported package (LearnedIndexConfig.cmake,
# targets, headers, the C++ static library and the C shared library) works.
# =============================================================================
cmake_minimum_required(VERSION 3.21)
project(learnedindex_package_consumer LANGUAGES C CXX)

find_package(LearnedIndex 0.5 REQUIRED CONFIG)

# A C program against the shared C API ...
add_executable(consumer main.c)
target_link_libraries(consumer PRIVATE LearnedIndex::learnedindex_c)
set_target_properties(consumer PROPERTIES C_STANDARD 11)

# ... and a C++ program against the static C++ library.
add_executable(consumer_cpp main.cpp)
target_link_libraries(consumer_cpp PRIVATE LearnedIndex::learnedindex)
