# CheckExports.cmake — CTest script: verify that a shared library exports
# exactly the public C API (li_* symbols) and nothing else.
#
#   cmake -DNM=<nm> -DLIB=<path to .so> -P CheckExports.cmake
#
# Leaking C++ symbols from a shared library causes ODR clashes with the host
# application's own STL or a second copy of this library. The linker
# version script (learnedindex_c.map) prevents that, and this test keeps it
# that way.
execute_process(COMMAND "${NM}" -D --defined-only "${LIB}"
                OUTPUT_VARIABLE out RESULT_VARIABLE rc ERROR_VARIABLE err)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "nm failed: ${err}")
endif()

string(REPLACE "\n" ";" lines "${out}")
set(exported 0)
set(leaked "")
foreach(line IN LISTS lines)
  # "<address> <type> <name>[@@version]"
  if(NOT line MATCHES "^[0-9a-fA-F]+ ([A-Za-z]) ([^ @]+)")
    continue()
  endif()
  set(type "${CMAKE_MATCH_1}")
  set(name "${CMAKE_MATCH_2}")
  # Linker-defined bookkeeping symbols and the version node itself.
  if(type STREQUAL "A" OR name MATCHES "^(_init|_fini|__bss_start|_edata|_end)$")
    continue()
  endif()
  if(name MATCHES "^li_")
    math(EXPR exported "${exported} + 1")
  else()
    list(APPEND leaked "${name}")
  endif()
endforeach()

if(leaked)
  message(FATAL_ERROR "non-API symbols exported from ${LIB}: ${leaked}")
endif()
if(exported LESS 12)
  message(FATAL_ERROR "expected the li_* API to be exported, found only ${exported} symbols")
endif()
message(STATUS "OK: ${exported} li_* symbols exported, nothing else")
