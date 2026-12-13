// =============================================================================
// sys/cpu.cpp — Linux implementation of CPU pinning and topology queries,
// with portable fallbacks.
// =============================================================================
#include "learnedindex/sys/cpu.h"

#include <fstream>
#include <string>

#if defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#include <cerrno>
#include <cstring>
#else
#include <sys/resource.h>
#endif

namespace learnedindex::sys {

std::vector<int> allowed_cpus() {
  std::vector<int> cpus;
#if defined(__linux__)
  // Read this thread's affinity mask and list the CPUs set in it.
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof set, &set) == 0) {
    for (std::size_t cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (CPU_ISSET(cpu, &set)) cpus.push_back(static_cast<int>(cpu));
    }
  }
#endif
  if (cpus.empty()) cpus.push_back(0);  // unknown: assume a single CPU 0
  return cpus;
}

long cpu_max_freq_khz(int cpu) {
  // cpufreq publishes each core's highest frequency, in kHz, in sysfs.
  std::ifstream in("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                   "/cpufreq/cpuinfo_max_freq");
  long khz = -1;
  if (in >> khz) return khz;
  return -1;
}

int fastest_cpu() {
  const std::vector<int> cpus = allowed_cpus();
  int best = cpus.back();  // fallback: highest-numbered allowed CPU
  long best_khz = -1;
  for (const int cpu : cpus) {
    const long khz = cpu_max_freq_khz(cpu);
    // ">=" makes ties go to the higher-numbered CPU.
    if (khz >= 0 && khz >= best_khz) {
      best_khz = khz;
      best = cpu;
    }
  }
  return best;
}

bool set_thread_affinity(const std::vector<int>& cpus, std::string* error) {
#if defined(__linux__)
  if (cpus.empty()) {
    if (error) *error = "empty CPU list";
    return false;
  }
  // Build the mask: the scheduler may run this thread only on these CPUs.
  cpu_set_t set;
  CPU_ZERO(&set);
  for (const int cpu : cpus) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) {
      if (error) *error = "CPU index out of range";
      return false;
    }
    CPU_SET(static_cast<std::size_t>(cpu), &set);
  }
  if (sched_setaffinity(0, sizeof set, &set) != 0) {
    if (error) *error = std::strerror(errno);
    return false;
  }
  return true;
#else
  (void)cpus;
  if (error) *error = "thread affinity is not supported on this OS";
  return false;
#endif
}

bool pin_current_thread(int cpu, std::string* error) {
  // A mask with exactly one CPU set.
  return set_thread_affinity({cpu}, error);
}

int current_cpu() {
#if defined(__linux__)
  return sched_getcpu();
#else
  return -1;
#endif
}

ThreadUsage thread_usage() {
  rusage ru{};
#if defined(__linux__)
  getrusage(RUSAGE_THREAD, &ru);  // this thread only
#else
  getrusage(RUSAGE_SELF, &ru);    // whole process
#endif
  ThreadUsage u;
  u.minor_faults = ru.ru_minflt;
  u.major_faults = ru.ru_majflt;
  u.voluntary_switches = ru.ru_nvcsw;
  u.involuntary_switches = ru.ru_nivcsw;
  return u;
}

}  // namespace learnedindex::sys
