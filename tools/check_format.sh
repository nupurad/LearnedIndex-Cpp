#!/usr/bin/env bash
# =============================================================================
# check_format.sh — verify (default) or apply (--fix) clang-format.
#
# The clang-format version is pinned because formatting differs between
# releases: CI installs exactly this version with pip, and so should you:
#     pip install clang-format==18.1.8
#
# Usage:  tools/check_format.sh          # exit 1 if any file needs formatting
#         tools/check_format.sh --fix    # rewrite files in place
# =============================================================================
set -euo pipefail

readonly REQUIRED_VERSION="18.1.8"
readonly CLANG_FORMAT="${CLANG_FORMAT:-clang-format}"

# Step 1: refuse to run with a different clang-format version.
version=$("$CLANG_FORMAT" --version | sed -E 's/.*version ([0-9.]+).*/\1/')
if [[ "$version" != "$REQUIRED_VERSION" ]]; then
  echo "error: clang-format $REQUIRED_VERSION required, found $version" >&2
  echo "       pip install clang-format==$REQUIRED_VERSION" >&2
  exit 2
fi

# Step 2: every C/C++ source tracked by the project (not build trees).
cd "$(dirname "$0")/.."
# (A read loop rather than mapfile, so macOS's bash 3.2 can run this too.)
files=()
while IFS= read -r f; do files+=("$f"); done < <(find include src bench tests examples \
  -type f \( -name '*.h' -o -name '*.cpp' -o -name '*.c' \) | sort)

# Step 3: fix in place, or report and fail on any difference.
if [[ "${1:-}" == "--fix" ]]; then
  "$CLANG_FORMAT" -i "${files[@]}"
  echo "formatted ${#files[@]} files"
else
  "$CLANG_FORMAT" --dry-run --Werror "${files[@]}"
  echo "OK: ${#files[@]} files are clang-format clean"
fi
