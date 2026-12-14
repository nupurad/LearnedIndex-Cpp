#!/usr/bin/env bash
# =============================================================================
# android_run.sh — run the cross-compiled tests and benchmark on an Android
# phone over adb (USB debugging enabled).
#
# Build first:
#   export ANDROID_NDK_HOME=/path/to/android-ndk-r27c
#   cmake --preset android-arm64 && cmake --build --preset android-arm64 -j
#
# Then:
#   tools/android_run.sh                 # unit tests + C API example
#   tools/android_run.sh --bench         # ... and li_bench (1M keys)
#   tools/android_run.sh --bench --n 5000000
#
# Everything runs from /data/local/tmp (the shell user's scratch directory).
# On a Snapdragon device this gives real NEON/Kryo or Oryon numbers. Android
# sets kernel.perf_event_paranoid=3, so li_bench reports getrusage figures
# instead of hardware counters unless the device is rooted or a debug build.
# =============================================================================
set -euo pipefail

BUILD_DIR=${BUILD_DIR:-build/android-arm64}
REMOTE=/data/local/tmp/learnedindex
RUN_BENCH=0
BENCH_ARGS=(--n 1000000)

# Step 1: arguments.
if [[ "${1:-}" == "--bench" ]]; then
  RUN_BENCH=1
  shift
  if [[ $# -gt 0 ]]; then BENCH_ARGS=("$@"); fi
fi

# Step 2: a device must be attached and the build must exist.
command -v adb >/dev/null || { echo "error: adb not found (Android platform-tools)" >&2; exit 2; }
adb get-state >/dev/null 2>&1 || { echo "error: no device attached (adb devices)" >&2; exit 2; }
for f in tests/learnedindex_tests li_c_example liblearnedindex_c.so li_bench; do
  [[ -e "$BUILD_DIR/$f" ]] || { echo "error: $BUILD_DIR/$f missing: build the android-arm64 preset" >&2; exit 2; }
done

# Step 3: report the device, then push the binaries.
echo "device: $(adb shell getprop ro.product.model) / $(adb shell getprop ro.soc.model 2>/dev/null)" \
     "/ Android $(adb shell getprop ro.build.version.release)"
adb shell "mkdir -p $REMOTE"
adb push "$BUILD_DIR/tests/learnedindex_tests" "$BUILD_DIR/li_c_example" \
         "$BUILD_DIR/li_bench" "$REMOTE/" >/dev/null
# The C API library is pushed under both names the example may record as its
# dependency: CMake omits SONAME versioning for Android targets, but a
# versioned name costs nothing to provide as well.
adb push "$BUILD_DIR/liblearnedindex_c.so" "$REMOTE/liblearnedindex_c.so" >/dev/null
adb shell "cp $REMOTE/liblearnedindex_c.so $REMOTE/liblearnedindex_c.so.0"
adb shell "chmod 755 $REMOTE/learnedindex_tests $REMOTE/li_c_example $REMOTE/li_bench"

# Step 4: run. LD_LIBRARY_PATH lets the binaries find liblearnedindex_c.so;
# adb shell returns the remote exit status (Android 7+).
status=0
echo "== unit tests"
adb shell "cd $REMOTE && LD_LIBRARY_PATH=$REMOTE ./learnedindex_tests --gtest_brief=1" || status=1
echo "== C API example"
adb shell "cd $REMOTE && LD_LIBRARY_PATH=$REMOTE ./li_c_example $REMOTE/example.lim" || status=1
if [[ $RUN_BENCH -eq 1 ]]; then
  echo "== li_bench ${BENCH_ARGS[*]}"
  adb shell "cd $REMOTE && ./li_bench ${BENCH_ARGS[*]}" || status=1
fi
exit $status
