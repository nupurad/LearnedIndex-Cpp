// =============================================================================
// data_generator.cpp — synthetic datasets and query streams.
// =============================================================================
#include "learnedindex/data_generator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

#include "learnedindex/detail/fdlibm.h"
#include "learnedindex/detail/java_math.h"
#include "learnedindex/java_random.h"

namespace learnedindex {

void validate_sorted_keys(KeyView keys) {
  // Check 1: an empty index has nothing to model.
  if (keys.empty()) throw std::invalid_argument("sorted_keys must be non-empty");
  // Check 2: every position must fit in a 32-bit Position.
  if (keys.size() > kMaxKeys) {
    throw std::invalid_argument("too many keys: " + std::to_string(keys.size()) +
                                " (max " + std::to_string(kMaxKeys) + ")");
  }
  // Check 3: non-decreasing order (equal neighbours are allowed).
  for (std::size_t i = 1; i < keys.size(); ++i) {
    if (keys[i] < keys[i - 1]) {
      throw std::invalid_argument("sorted_keys must be ascending; failed at i=" +
                                  std::to_string(i));
    }
  }
}

namespace data {

namespace {
// Java's nextInt(bound) takes an int, so a key count must fit in int32.
std::int32_t to_java_bound(std::size_t n) {
  if (n == 0 || n > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument("key count must be in [1, INT32_MAX]");
  }
  return static_cast<std::int32_t>(n);
}

// Java's nextInt(bound) returns a non-negative int: convert it to an index.
std::size_t to_index(std::int32_t v) { return static_cast<std::size_t>(v); }
}  // namespace

std::vector<Key> sequential(std::size_t n, Key start) {
  // Fill start, start+1, ... with one write per key.
  std::vector<Key> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = start + static_cast<Key>(i);
  return out;
}

std::vector<Key> uniform(std::size_t n, Key min, Key max, std::int64_t seed) {
  if (max <= min) {
    throw std::invalid_argument("max must be > min, got [" + std::to_string(min) + "," +
                                std::to_string(max) + ")");
  }
  // max - min must not overflow (Java would silently wrap here).
  if (min < 0 && max > std::numeric_limits<Key>::max() + min) {
    throw std::invalid_argument("uniform: range [min, max) does not fit in int64");
  }
  JavaRandom rng(seed);
  const Key range = max - min;
  std::vector<Key> raw(n);
  for (std::size_t i = 0; i < n; ++i) {
    // floorMod keeps the remainder in [0, range) even for negative nextLong().
    raw[i] = min + detail::floor_mod(rng.next_long(), range);
  }
  sort_and_dedupe(raw);
  return raw;
}

std::vector<Key> lognormal(std::size_t n, double mu, double sigma, std::int64_t seed) {
  JavaRandom rng(seed);
  std::vector<Key> raw(n);
  for (std::size_t i = 0; i < n; ++i) {
    // Step 1: a standard-normal sample.
    const double normal_sample = rng.next_gaussian();
    // Step 2: exponentiate to get a lognormal sample, then scale it up so that
    // distinct samples become distinct integers. fdlibm_exp reproduces
    // Java's (Strict)Math.exp bit for bit; std::exp would differ slightly.
    const double lognormal_sample = detail::fdlibm_exp(mu + sigma * normal_sample);
    const double scaled = lognormal_sample * 1e9;
    // Step 3: Java clamps to [0, Long.MAX_VALUE] and then truncates.
    // java_double_to_long reproduces that saturation (a plain C++ cast of an
    // out-of-range double is undefined behaviour).
    raw[i] = (scaled < 0) ? 0 : detail::java_double_to_long(scaled);
  }
  sort_and_dedupe(raw);
  return raw;
}

void sort_and_dedupe(std::vector<Key>& keys) {
  // Sort, then std::unique moves the distinct keys to the front, and erase
  // drops the leftover tail.
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  // Give back unused capacity, so memory measurements stay honest.
  keys.shrink_to_fit();
}

std::vector<Key> sample_queries(KeyView keys, std::size_t num_queries, std::int64_t seed) {
  const std::int32_t bound = to_java_bound(keys.size());
  JavaRandom rng(seed);
  std::vector<Key> out(num_queries);
  // Each query is a uniformly random existing key (sampling with replacement).
  for (std::size_t i = 0; i < num_queries; ++i) out[i] = keys[to_index(rng.next_int(bound))];
  return out;
}

std::vector<Key> sample_queries_with_misses(KeyView keys, std::size_t num_queries,
                                            double miss_rate, std::int64_t seed) {
  if (!(miss_rate >= 0.0 && miss_rate <= 1.0)) {
    throw std::invalid_argument("miss_rate must be in [0,1], got " + std::to_string(miss_rate));
  }
  const std::int32_t bound = to_java_bound(keys.size());
  JavaRandom rng(seed);
  // A hash set of every key, so candidate misses can be checked in O(1).
  const std::unordered_set<Key> known(keys.begin(), keys.end());

  std::vector<Key> out(num_queries);
  for (std::size_t i = 0; i < num_queries; ++i) {
    if (rng.next_double() < miss_rate) {
      // Miss: an existing key plus an odd offset in {1, 3, ..., 13}. Retry up
      // to 8 times if the candidate happens to exist (the same give-up rule as
      // Java, so a rare "miss" query can actually be a hit).
      Key candidate = 0;
      int tries = 0;
      do {
        const std::size_t idx = to_index(rng.next_int(bound));
        const std::int64_t odd_offset = rng.next_int(7) * 2 + 1;
        // Wrapping add: the lognormal dataset contains INT64_MAX itself,
        // and Java's long addition silently wraps past it.
        candidate = detail::wrapping_add(keys[idx], odd_offset);
        ++tries;
      } while (known.count(candidate) != 0 && tries < 8);
      out[i] = candidate;
    } else {
      // Hit: a uniformly random existing key.
      out[i] = keys[to_index(rng.next_int(bound))];
    }
  }
  return out;
}

}  // namespace data
}  // namespace learnedindex
