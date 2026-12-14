// =============================================================================
// sys/perf_counters.cpp — perf_event_open(2) wrapper (Linux), stub elsewhere.
// =============================================================================
#include "learnedindex/sys/perf_counters.h"

#include <cmath>
#include <fstream>
#include <limits>
#include <string>
#include <utility>

#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#endif

namespace learnedindex::sys {

const char* to_string(PerfEvent event) noexcept {
  switch (event) {
    case PerfEvent::kCycles:
      return "cycles";
    case PerfEvent::kInstructions:
      return "instr";
    case PerfEvent::kBranchMisses:
      return "br-miss";
    case PerfEvent::kL1DReadMisses:
      return "L1D-miss";
    case PerfEvent::kLLCReadMisses:
      return "LLC-miss";
    case PerfEvent::kDTLBReadMisses:
      return "dTLB-miss";
    case PerfEvent::kTaskClock:
      return "task-clock-ns";
    case PerfEvent::kPageFaults:
      return "page-faults";
    case PerfEvent::kContextSwitches:
      return "ctx-switches";
  }
  return "?";
}

std::vector<PerfEvent> default_hardware_events() {
  return {PerfEvent::kCycles,        PerfEvent::kInstructions,  PerfEvent::kBranchMisses,
          PerfEvent::kL1DReadMisses, PerfEvent::kLLCReadMisses, PerfEvent::kDTLBReadMisses};
}

int perf_event_paranoid() {
  std::ifstream in("/proc/sys/kernel/perf_event_paranoid");
  int level = std::numeric_limits<int>::max();
  in >> level;
  return level;
}

#if defined(__linux__)

namespace {

// Maps our enum onto the kernel's (type, config) pair.
bool encode(PerfEvent e, __u32& type, __u64& config) {
  // Generic cache events are encoded as cache | (op << 8) | (result << 16).
  // (__u32/__u64 are the kernel ABI types used by perf_event_attr.)
  auto cache = [](__u64 which) -> __u64 {
    return which | (__u64{PERF_COUNT_HW_CACHE_OP_READ} << 8) |
           (__u64{PERF_COUNT_HW_CACHE_RESULT_MISS} << 16);
  };
  switch (e) {
    case PerfEvent::kCycles:
      type = PERF_TYPE_HARDWARE;
      config = PERF_COUNT_HW_CPU_CYCLES;
      return true;
    case PerfEvent::kInstructions:
      type = PERF_TYPE_HARDWARE;
      config = PERF_COUNT_HW_INSTRUCTIONS;
      return true;
    case PerfEvent::kBranchMisses:
      type = PERF_TYPE_HARDWARE;
      config = PERF_COUNT_HW_BRANCH_MISSES;
      return true;
    case PerfEvent::kL1DReadMisses:
      type = PERF_TYPE_HW_CACHE;
      config = cache(PERF_COUNT_HW_CACHE_L1D);
      return true;
    case PerfEvent::kLLCReadMisses:
      type = PERF_TYPE_HW_CACHE;
      config = cache(PERF_COUNT_HW_CACHE_LL);
      return true;
    case PerfEvent::kDTLBReadMisses:
      type = PERF_TYPE_HW_CACHE;
      config = cache(PERF_COUNT_HW_CACHE_DTLB);
      return true;
    case PerfEvent::kTaskClock:
      type = PERF_TYPE_SOFTWARE;
      config = PERF_COUNT_SW_TASK_CLOCK;
      return true;
    case PerfEvent::kPageFaults:
      type = PERF_TYPE_SOFTWARE;
      config = PERF_COUNT_SW_PAGE_FAULTS;
      return true;
    case PerfEvent::kContextSwitches:
      type = PERF_TYPE_SOFTWARE;
      config = PERF_COUNT_SW_CONTEXT_SWITCHES;
      return true;
  }
  return false;
}

// glibc provides no wrapper for this system call.
int perf_event_open(perf_event_attr* attr, int group_fd) {
  return static_cast<int>(syscall(SYS_perf_event_open, attr, /*pid=*/0, /*cpu=*/-1, group_fd, 0UL));
}

}  // namespace

PerfCounterGroup::PerfCounterGroup(const std::vector<PerfEvent>& events) {
  for (const PerfEvent e : events) {
    perf_event_attr attr{};
    attr.size = sizeof(attr);
    if (!encode(e, attr.type, attr.config)) continue;
    attr.disabled = fds_.empty() ? 1 : 0;  // the leader starts disabled and gates the group
    attr.exclude_kernel = 1;               // user-space work only (needs less privilege)
    attr.exclude_hv = 1;
    // One read() of the leader returns every member's value, its id, and the
    // enabled/running times used for multiplexing correction.
    attr.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_ID | PERF_FORMAT_TOTAL_TIME_ENABLED |
                       PERF_FORMAT_TOTAL_TIME_RUNNING;

    const int fd = perf_event_open(&attr, fds_.empty() ? -1 : fds_.front());
    if (fd < 0) {
      // Record the first failure with a useful hint, then try the next event.
      if (error_.empty()) {
        error_ = std::string(to_string(e)) + ": " + std::strerror(errno);
        if (errno == EACCES || errno == EPERM) {
          error_ += " (kernel.perf_event_paranoid=" + std::to_string(perf_event_paranoid()) +
                    "; needs <= 2, or CAP_PERFMON)";
        } else if (errno == ENOENT || errno == EOPNOTSUPP || errno == ENODEV) {
          error_ += " (no PMU exposed: VM or unsupported event)";
        }
      }
      continue;
    }
    std::uint64_t id = 0;
    ioctl(fd, PERF_EVENT_IOC_ID, &id);  // kernel id, to match values on read
    fds_.push_back(fd);
    ids_.push_back(id);
    events_.push_back(e);
  }
}

void PerfCounterGroup::start() noexcept {
  if (fds_.empty()) return;
  // Reset and enable the whole group through its leader.
  ioctl(fds_.front(), PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
  ioctl(fds_.front(), PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
}

void PerfCounterGroup::stop() noexcept {
  if (fds_.empty()) return;
  ioctl(fds_.front(), PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
}

std::vector<PerfCounterGroup::Sample> PerfCounterGroup::read() const {
  std::vector<Sample> out;
  if (fds_.empty()) return out;
  // Layout of a group read with the format flags set above:
  //   u64 nr; u64 time_enabled; u64 time_running; { u64 value; u64 id; } [nr]
  std::vector<std::uint64_t> buf(3 + 2 * fds_.size());
  const ssize_t got = ::read(fds_.front(), buf.data(), buf.size() * sizeof(std::uint64_t));
  const double nan = std::numeric_limits<double>::quiet_NaN();
  if (got < static_cast<ssize_t>(3 * sizeof(std::uint64_t))) {
    for (const PerfEvent e : events_) out.push_back({e, nan});
    return out;
  }
  const std::uint64_t nr = buf[0];
  const double enabled = static_cast<double>(buf[1]);
  const double running = static_cast<double>(buf[2]);
  // Multiplexing correction: if the group was on the PMU only part of the
  // time, extrapolate. If it never ran, the counts are unknown.
  const double scale = running > 0.0 ? enabled / running : nan;
  for (std::size_t k = 0; k < events_.size(); ++k) {
    double value = nan;
    for (std::uint64_t i = 0; i < nr && 3 + 2 * i + 1 < buf.size(); ++i) {
      if (buf[3 + 2 * i + 1] == ids_[k]) value = static_cast<double>(buf[3 + 2 * i]) * scale;
    }
    out.push_back({events_[k], value});
  }
  return out;
}

void PerfCounterGroup::close_all() noexcept {
  for (const int fd : fds_) close(fd);
  fds_.clear();
  ids_.clear();
  events_.clear();
}

#else  // !__linux__

PerfCounterGroup::PerfCounterGroup(const std::vector<PerfEvent>& /*events*/)
    : error_("perf_event_open is only available on Linux") {}
void PerfCounterGroup::start() noexcept {}
void PerfCounterGroup::stop() noexcept {}
std::vector<PerfCounterGroup::Sample> PerfCounterGroup::read() const { return {}; }
void PerfCounterGroup::close_all() noexcept {}

#endif

PerfCounterGroup::~PerfCounterGroup() { close_all(); }

PerfCounterGroup::PerfCounterGroup(PerfCounterGroup&& other) noexcept
    : fds_(std::move(other.fds_)),
      ids_(std::move(other.ids_)),
      events_(std::move(other.events_)),
      error_(std::move(other.error_)) {
  other.fds_.clear();
}

PerfCounterGroup& PerfCounterGroup::operator=(PerfCounterGroup&& other) noexcept {
  if (this != &other) {
    close_all();
    fds_ = std::move(other.fds_);
    ids_ = std::move(other.ids_);
    events_ = std::move(other.events_);
    error_ = std::move(other.error_);
    other.fds_.clear();
  }
  return *this;
}

}  // namespace learnedindex::sys
