#!/usr/bin/env bash
# =============================================================================
# callgrind_lookup.sh — simulated cache and branch behaviour PER LOOKUP, for
# machines where hardware counters are unavailable (VMs, containers,
# perf_event_paranoid > 2).
#
# Valgrind's callgrind runs li_bench on a simulated CPU, with a cache
# hierarchy (L1 instruction, L1 data, last level) and a branch predictor.
# --toggle-collect restricts counting to the timed single-lookup loop
# (timed_lookup_pass), so index building, data generation, warm-up and
# correctness checks are excluded. The simulated caches still see the
# warm-up, so they start warm.
#
# Usage:
#   tools/callgrind_lookup.sh <li_bench> <dataset> <row label> [keys] [queries]
# Example:
#   tools/callgrind_lookup.sh build/release/li_bench uniform 'std::map' 1000000 200000
#
# Output, per lookup:
#   instr      instructions executed               (Ir)
#   L1D miss   L1 data-cache read misses           (D1mr)
#   LL miss    last-level-cache read misses        (DLmr): DRAM accesses
#   br miss    mispredicted branches (cond.+ind.)  (Bcm + Bim)
#
# These are simulations, not measurements: absolute numbers depend on the
# modelled cache sizes. Use them to compare indexes, not to predict
# nanoseconds. Requires valgrind; run under ~50-100x slowdown.
#
# The cache geometry is fixed rather than copied from the host (a cloud
# server's 100+ MB L3 would hold every structure and report zero
# last-level misses). Default: a mobile-class core, with a 64 KB 4-way L1D
# and an 8 MB 16-way last-level cache with 64-byte lines. Override with
#   CG_CACHE="--D1=32768,8,64 --LL=33554432,16,64" tools/callgrind_lookup.sh ...
# Valgrind models no TLB, so page-size effects do not show up here.
# =============================================================================
set -euo pipefail

if [[ $# -lt 3 ]]; then
  sed -n '2,30p' "$0"
  exit 2
fi
BENCH=$1
DATASET=$2
LABEL=$3
KEYS=${4:-1000000}
QUERIES=${5:-200000}
CACHE=${CG_CACHE:---I1=65536,4,64 --D1=65536,4,64 --LL=8388608,16,64}
OUT=$(mktemp -t callgrind.XXXXXX)
trap 'rm -f "$OUT"' EXIT

# Step 1: run the single row under callgrind, collecting only inside
# timed_lookup_pass. One timed pass, so totals / QUERIES = per lookup.
valgrind --tool=callgrind --callgrind-out-file="$OUT" \
  --cache-sim=yes --branch-sim=yes $CACHE \
  --collect-atstart=no --toggle-collect='*timed_lookup_pass*' \
  "$BENCH" --n "$KEYS" --queries "$QUERIES" --warmup "$QUERIES" --repeats 1 \
  --dataset "$DATASET" --only "$LABEL" --no-pin --no-counters >/dev/null 2>&1

# Step 2: the "events:" line names the columns, and the "summary:" (or
# "totals:") line holds the program totals. Divide the ones we report by
# the number of queries.
awk -v q="$QUERIES" -v label="$LABEL" -v ds="$DATASET" '
  /^events:/  { for (i = 2; i <= NF; i++) col[$i] = i - 1 }
  /^summary:/ || /^totals:/ { for (i = 2; i <= NF; i++) v[i - 1] = $i }
  END {
    br = v[col["Bcm"]] + v[col["Bim"]]
    printf "%-40s %-10s instr %7.1f  L1D miss %6.2f  LL miss %6.2f  br miss %5.2f\n",
           label, ds, v[col["Ir"]] / q, v[col["D1mr"]] / q, v[col["DLmr"]] / q, br / q
  }' "$OUT"
