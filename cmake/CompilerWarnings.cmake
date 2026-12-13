# learnedindex_set_warnings(<target>)
#
# Applies a strict warning set to <target>. -Wconversion / -Wsign-conversion
# are deliberately enabled: index code mixes 64-bit keys, 32-bit positions,
# size_t and double, and every narrowing conversion should be explicit.
function(learnedindex_set_warnings target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(flags
      -Wall                # the common warning set
      -Wextra              # extra checks (unused parameters, etc.)
      -Wpedantic           # reject non-ISO extensions
      -Wshadow             # a local variable hides another name
      -Wconversion         # implicit narrowing conversions
      -Wsign-conversion    # implicit signed <-> unsigned conversions
      -Wdouble-promotion   # float silently promoted to double
      -Wold-style-cast     # C casts hide intent; use static_cast
      -Wnon-virtual-dtor   # polymorphic class without virtual destructor
      -Woverloaded-virtual # a derived function hides a virtual one
    )
    if(LEARNEDINDEX_WARNINGS_AS_ERRORS)
      list(APPEND flags -Werror)
    endif()
  elseif(MSVC)
    set(flags /W4 /permissive-)
    if(LEARNEDINDEX_WARNINGS_AS_ERRORS)
      list(APPEND flags /WX)
    endif()
  endif()
  target_compile_options(${target} PRIVATE ${flags})
endfunction()
