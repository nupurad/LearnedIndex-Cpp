// =============================================================================
// sys/perf_counters.h — hardware event counters via Linux perf_event_open(2).
//
// The CPU's performance monitoring unit (PMU) counts micro-architectural
// events: cycles, retired instructions, branch mispredictions, cache and TLB
// misses. Dividing them by the number of lookups explains *why* one index is
// faster than another (fewer cache misses? fewer mispredicts? more
// instruction-level parallelism?) instead of just reporting that it is.
//
// The events are opened as ONE group, so the kernel schedules them onto the
// PMU together and they measure exactly the same interval. When more events
// are requested than the PMU has counters, the kernel time-multiplexes the
// group, and the counts are scaled by time_enabled / time_running.
//
// perf_event_open is often restricted: by /proc/sys/kernel/perf_event_paranoid,
// by container seccomp policies, or because a VM exposes no PMU at all.
// PerfCounterGroup never throws on that. It reports available() == false
// and a readable error(), and callers fall back to sys::thread_usage().
// =============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace learnedindex::sys {

enum class PerfEvent {
  // Hardware (PMU) events
  kCycles,
  kInstructions,
  kBranchMisses,
  kL1DReadMisses,   // L1 data-cache read misses
  kLLCReadMisses,   // last-level-cache read misses (usually go to DRAM)
  kDTLBReadMisses,  // data-TLB read misses (page-table walks)
  // Software (kernel) events: available even without a PMU
  kTaskClock,       // nanoseconds on CPU
  kPageFaults,
  kContextSwitches,
};

// Short display name, e.g. "L1D-miss".
const char* to_string(PerfEvent event) noexcept;

// The six hardware events li_bench reports per lookup.
std::vector<PerfEvent> default_hardware_events();

// Value of /proc/sys/kernel/perf_event_paranoid, or a very large value if
// unreadable. Above 2, unprivileged hardware counting is blocked (Debian and
// Ubuntu kernels use 4 to block everything; Android uses 3).
int perf_event_paranoid();

class PerfCounterGroup {
 public:
  struct Sample {
    PerfEvent event;
    double value;  // scaled for multiplexing; NaN if the group never ran
  };

  // Opens every requested event that the kernel accepts, counting the
  // calling thread in user space only. Events that fail are skipped.
  explicit PerfCounterGroup(std::vector<PerfEvent> events = default_hardware_events());
  ~PerfCounterGroup();
  PerfCounterGroup(PerfCounterGroup&& other) noexcept;
  PerfCounterGroup& operator=(PerfCounterGroup&& other) noexcept;
  PerfCounterGroup(const PerfCounterGroup&) = delete;
  PerfCounterGroup& operator=(const PerfCounterGroup&) = delete;

  // True if at least one event could be opened.
  bool available() const noexcept { return !fds_.empty(); }

  // Why events could not be opened (empty if all succeeded).
  const std::string& error() const noexcept { return error_; }

  // Events actually being counted, in group order.
  const std::vector<PerfEvent>& events() const noexcept { return events_; }

  // Zero all counters and start counting.
  void start() noexcept;
  // Stop counting (values stay readable).
  void stop() noexcept;
  // Current values, one Sample per entry of events().
  std::vector<Sample> read() const;

 private:
  void close_all() noexcept;

  std::vector<int> fds_;              // fds_[0] is the group leader
  std::vector<std::uint64_t> ids_;    // kernel ids, to match group reads
  std::vector<PerfEvent> events_;
  std::string error_;
};

}  // namespace learnedindex::sys
