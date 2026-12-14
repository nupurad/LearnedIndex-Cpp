#!/usr/bin/env bash
# =============================================================================
# run_clang_tidy.sh — run clang-tidy (.clang-tidy policy) over every source.
#
# Needs a configured build directory with compile_commands.json (all presets
# export one). CI uses clang-tidy 18 from Ubuntu 24.04; set CLANG_TIDY to
# choose another binary.
#
# Usage: tools/run_clang_tidy.sh <build-dir>
# Exit status: 0 if clean, 1 if any file has findings (warnings are errors).
# =============================================================================
set -euo pipefail

BUILD_DIR=${1:?usage: run_clang_tidy.sh <build-dir>}
CLANG_TIDY=${CLANG_TIDY:-clang-tidy}
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)}

if [[ ! -f "$BUILD_DIR/compile_commands.json" ]]; then
  echo "error: $BUILD_DIR/compile_commands.json not found (configure first)" >&2
  exit 2
fi

cd "$(dirname "$0")/.."
# Step 1: the translation units to analyse (headers are covered through them,
# via HeaderFilterRegex in .clang-tidy).
# (A read loop rather than mapfile, so macOS's bash 3.2 can run this too.)
files=()
while IFS= read -r f; do files+=("$f"); done < <(find src bench tests examples -type f \( -name '*.cpp' -o -name '*.c' \) | sort)

# Step 2: analyse them in parallel. xargs exits non-zero if any clang-tidy
# run failed (with WarningsAsErrors, any finding is a failure).
echo "clang-tidy: $("$CLANG_TIDY" --version | grep -m1 -o 'version [0-9.]*'), ${#files[@]} files, $JOBS jobs"
log=$(mktemp)
trap 'rm -f "$log"' EXIT
status=0
printf '%s\n' "${files[@]}" |
  xargs -P "$JOBS" -I{} "$CLANG_TIDY" -p "$BUILD_DIR" --quiet {} >"$log" 2>&1 || status=$?

# Step 3: show the findings without clang-tidy's "N warnings generated" noise.
# (grep exits 1 when it prints nothing, i.e. on a clean run, hence || true.)
grep -v -E '^[0-9]+ warnings? (and [0-9]+ errors? )?generated\.?$' "$log" || true
if [[ $status -ne 0 ]]; then
  echo "clang-tidy: findings (see above)" >&2
  exit 1
fi
echo "OK: clang-tidy clean"
