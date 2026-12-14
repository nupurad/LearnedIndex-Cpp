// =============================================================================
// data_generator.h — synthetic key distributions and query streams.
//
// Each generator matches the Java DataGenerator call for call (same
// java.util.Random sequence), so a given seed produces exactly the same keys
// in both languages.
// =============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "learnedindex/types.h"

namespace learnedindex::data {

// Keys start, start+1, ..., start+n-1. The CDF is a perfect straight line, the
// best case for a learned index.
std::vector<Key> sequential(std::size_t n, Key start);

// n keys drawn uniformly from [min, max), then sorted and de-duplicated, so
// the result can hold fewer than n keys.
std::vector<Key> uniform(std::size_t n, Key min, Key max, std::int64_t seed);

// n keys drawn from exp(N(mu, sigma)) * 1e9, then sorted and de-duplicated.
// The heavily curved CDF is the hard case for a linear stage-1 router.
std::vector<Key> lognormal(std::size_t n, double mu, double sigma, std::int64_t seed);

// Sorts `keys` ascending and removes duplicates in place.
void sort_and_dedupe(std::vector<Key>& keys);

// `num_queries` keys chosen uniformly (with replacement) from `keys`, so every
// query is a hit.
std::vector<Key> sample_queries(KeyView keys, std::size_t num_queries, std::int64_t seed);

// Like sample_queries, but about `miss_rate` of the queries are keys that are
// (very likely) absent: an existing key plus a small odd offset.
std::vector<Key> sample_queries_with_misses(KeyView keys, std::size_t num_queries, double miss_rate,
                                            std::int64_t seed);

}  // namespace learnedindex::data
