// =============================================================================
// Phase 3 system layer: CPU pinning, resource usage, huge-page allocation,
// perf_event counters, and the std::map node-layout option.
//
// Some facilities depend on the machine (a VM may expose no PMU; a kernel
// may forbid perf_event_open). Those tests check the graceful-failure path
// and are SKIPPED, with the reason printed, when the facility is missing.
// They never silently pass.
// =============================================================================
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "learnedindex/learnedindex.h"
#include "learnedindex/sys/cpu.h"
#include "learnedindex/sys/huge_pages.h"
#include "learnedindex/sys/perf_counters.h"

#if defined(__linux__)
#include <sched.h>
#endif

namespace li = learnedindex;
namespace sys = learnedindex::sys;

// ----------------------------------- CPU ------------------------------------

TEST(Cpu, FastestCpuIsAllowed) {
  const auto cpus = sys::allowed_cpus();
  ASSERT_FALSE(cpus.empty());
  EXPECT_TRUE(std::is_sorted(cpus.begin(), cpus.end()));
  const int fastest = sys::fastest_cpu();
  EXPECT_NE(std::find(cpus.begin(), cpus.end(), fastest), cpus.end());
}

#if defined(__linux__)
TEST(Cpu, PinningMovesTheThreadAndCanBeUndone) {
  const auto cpus = sys::allowed_cpus();
  const int target = cpus.front();
  std::string err;
  ASSERT_TRUE(sys::pin_current_thread(target, &err)) << err;
  EXPECT_EQ(sys::current_cpu(), target);
  EXPECT_EQ(sys::allowed_cpus(), std::vector<int>{target});
  // Restore the original mask so later tests are unaffected.
  // (Re-pinning to each CPU in turn is not needed: setting one CPU at a
  // time cannot widen the mask, so widen it directly.)
  cpu_set_t set;
  CPU_ZERO(&set);
  for (const int c : cpus) CPU_SET(static_cast<std::size_t>(c), &set);
  ASSERT_EQ(sched_setaffinity(0, sizeof set, &set), 0);
  EXPECT_EQ(sys::allowed_cpus(), cpus);
}
#endif

TEST(Cpu, PinningRejectsInvalidCpu) {
  std::string err;
  EXPECT_FALSE(sys::pin_current_thread(-1, &err));
  EXPECT_FALSE(err.empty());
}

TEST(Cpu, ThreadUsageCountsPageFaults) {
  const sys::ThreadUsage before = sys::thread_usage();
  {
    // Touch 16 MB of fresh memory: at least a few page faults. Writes go
    // through a volatile pointer so the compiler cannot elide the
    // allocation (Clang removes unused new/delete pairs).
    std::vector<char> big(16u << 20);
    volatile char* p = big.data();
    for (std::size_t i = 0; i < big.size(); i += 4096) p[i] = 1;
    EXPECT_EQ(p[4096], 1);
  }
  const sys::ThreadUsage after = sys::thread_usage();
  EXPECT_GT(after.minor_faults, before.minor_faults);
}

// -------------------------------- huge pages --------------------------------

TEST(HugePages, LargeAllocationIs2MBAlignedAndUsable) {
  const std::size_t bytes = 6u << 20;
  void* p = sys::allocate(bytes, 64, sys::PageSize::kHuge);
  ASSERT_NE(p, nullptr);
#if defined(__linux__)
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p) % sys::kHugePageBytes, 0u);
#endif
  auto* c = static_cast<unsigned char*>(p);
  for (std::size_t i = 0; i < bytes; i += 4096) c[i] = static_cast<unsigned char>(i);
  EXPECT_EQ(c[8192], static_cast<unsigned char>(8192));
  sys::deallocate(p, bytes, 64, sys::PageSize::kHuge);
}

TEST(HugePages, SmallAllocationsUseRegularPath) {
  EXPECT_FALSE(sys::uses_huge_path(4096, sys::PageSize::kHuge));
  EXPECT_FALSE(sys::uses_huge_path(64u << 20, sys::PageSize::kDefault));
  void* p = sys::allocate(1000, 128, sys::PageSize::kHuge);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p) % 128, 0u);
  sys::deallocate(p, 1000, 128, sys::PageSize::kHuge);
}

TEST(HugePages, KernelGrantsHugePagesWhenEnabled) {
  const std::string mode = sys::transparent_hugepage_mode();
  if (mode != "always" && mode != "madvise") GTEST_SKIP() << "THP mode is '" << mode << "'";
  sys::PageVector<std::int64_t, 64> v{sys::PageAllocator<std::int64_t, 64>(sys::PageSize::kHuge)};
  v.assign(1u << 20, 7);  // 8 MB, written (= faulted in) by assign
  const std::size_t granted = sys::huge_page_bytes(v.data());
  // THP is best effort (memory may be fragmented), so the test requires at
  // least one huge page, not all four.
  EXPECT_GE(granted, sys::kHugePageBytes) << "THP mode " << mode << " but no huge page granted";
}

TEST(HugePages, SPlusTreeInHugePagesGivesSameAnswers) {
  const auto keys = li::data::uniform(300'000, 0, 1'000'000'000'000LL, 11);  // ~2.4 MB of nodes
  li::SPlusTree small_pages;
  li::SPlusTree huge_pages(sys::PageSize::kHuge);
  small_pages.build(keys);
  huge_pages.build(keys);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(huge_pages.data()) % li::SPlusTree::kNodeAlign, 0u);
  EXPECT_EQ(huge_pages.name(), "S+Tree(B=16,2M-pages)");
  const auto queries = li::data::sample_queries_with_misses(keys, 20'000, 0.5, 3);
  for (const li::Key q : queries) ASSERT_EQ(huge_pages.lookup(q), small_pages.lookup(q));
}

// ------------------------------- perf events --------------------------------

TEST(PerfCounters, UnavailableGroupFailsGracefully) {
  // Whatever the machine, constructing and using a group must not throw or
  // crash, and an unusable group must explain itself.
  sys::PerfCounterGroup g;
  g.start();
  g.stop();
  const auto samples = g.read();
  EXPECT_EQ(samples.size(), g.events().size());
  if (!g.available()) {
    EXPECT_FALSE(g.error().empty());
  }
}

TEST(PerfCounters, SoftwareEventsCountWork) {
  sys::PerfCounterGroup g({sys::PerfEvent::kTaskClock, sys::PerfEvent::kPageFaults});
  if (!g.available()) GTEST_SKIP() << "perf_event_open unavailable: " << g.error();
  g.start();
  std::vector<char> big(8u << 20);
  volatile char* p = big.data();  // volatile: the allocation cannot be elided
  for (std::size_t i = 0; i < big.size(); i += 4096) p[i] = 1;
  volatile double sink = 0;
  for (int i = 0; i < 2'000'000; ++i) sink = sink + std::sqrt(static_cast<double>(i));
  g.stop();
  for (const auto& s : g.read()) {
    EXPECT_GT(s.value, 0.0) << sys::to_string(s.event);
  }
}

TEST(PerfCounters, HardwareEventsCountInstructions) {
  sys::PerfCounterGroup g({sys::PerfEvent::kInstructions, sys::PerfEvent::kCycles});
  if (!g.available()) GTEST_SKIP() << "no hardware counters: " << g.error();
  g.start();
  volatile std::int64_t sink = 0;
  for (std::int64_t i = 0; i < 10'000'000; ++i) sink = sink + i;
  g.stop();
  for (const auto& s : g.read()) {
    if (s.event == sys::PerfEvent::kInstructions) {
      EXPECT_GT(s.value, 1e7);
    }
  }
}

// ------------------------------ std::map layout -----------------------------

TEST(StdMapLayout, TreeOrderCopyKeepsAnswersAndMemory) {
  const auto keys = li::data::uniform(50'000, 0, 1'000'000'000LL, 12);
  li::StdMapIndex a;
  li::StdMapIndex b(li::MapLayout::kTreeOrderCopy);
  a.build(keys);
  b.build(keys);
  EXPECT_EQ(a.memory_bytes(), b.memory_bytes());  // the temporary was freed
  EXPECT_EQ(b.name(), "std::map(tree-order nodes)");
  const auto queries = li::data::sample_queries_with_misses(keys, 20'000, 0.4, 4);
  for (const li::Key q : queries) ASSERT_EQ(a.lookup(q), b.lookup(q));
}

TEST(StdMapLayout, ArenaMapPacksNodesWithoutHeaders) {
  const auto keys = li::data::uniform(50'000, 0, 1'000'000'000LL, 13);
  li::StdMapIndex heap;
  li::ArenaMapIndex arena;
  li::ArenaMapIndex arena_tree(li::MapLayout::kTreeOrderCopy);
  heap.build(keys);
  arena.build(keys);
  arena_tree.build(keys);
  // Exactly one node per key, packed: the node bytes divide evenly by n, and
  // a node holds at least three tree pointers plus the (key, position) pair.
  const std::size_t n = keys.size();
  const std::size_t node_bytes = arena.memory_bytes() - sizeof(std::pmr::map<li::Key, li::Position>);
  EXPECT_EQ(node_bytes % n, 0u);
  EXPECT_GE(node_bytes / n, 3 * sizeof(void*) + sizeof(std::pair<const li::Key, li::Position>));
  EXPECT_EQ(arena.memory_bytes(), arena_tree.memory_bytes());
  const auto queries = li::data::sample_queries_with_misses(keys, 20'000, 0.4, 5);
  for (const li::Key q : queries) {
    ASSERT_EQ(arena.lookup(q), heap.lookup(q));
    ASSERT_EQ(arena_tree.lookup(q), heap.lookup(q));
  }
}
