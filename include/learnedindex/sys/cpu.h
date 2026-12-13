// =============================================================================
// sys/cpu.h — CPU topology, thread pinning and per-thread resource usage.
//
// Why pin: if the OS migrates the benchmark thread between cores mid-run, its
// caches and branch predictor go cold and the timing gets noisy. On
// heterogeneous (big.LITTLE) SoCs such as Snapdragon, where cores differ in
// speed and cache size, the same code can also run 2-3x slower on an
// efficiency core. li_bench therefore pins itself to the fastest core.
//
// Linux implements all of this with sched_getaffinity / sched_setaffinity,
// cpufreq in sysfs and getrusage(RUSAGE_THREAD). On other systems the
// functions degrade gracefully: pinning reports "unsupported", and usage
// figures are process-wide.
// =============================================================================
#pragma once

#include <string>
#include <vector>

namespace learnedindex::sys {

// CPUs this thread is currently allowed to run on (its affinity mask), in
// increasing order. Never empty: falls back to {0} when unknown.
std::vector<int> allowed_cpus();

// Maximum frequency of `cpu` in kHz, from
// /sys/devices/system/cpu/cpuN/cpufreq/cpuinfo_max_freq, or -1 if the
// kernel does not expose cpufreq (common in VMs).
long cpu_max_freq_khz(int cpu);

// The allowed CPU with the highest maximum frequency. That is the "prime" or
// "performance" core on big.LITTLE parts. Ties, and machines without cpufreq,
// resolve to the highest-numbered allowed CPU (prime cores are numbered last
// on Snapdragon).
int fastest_cpu();

// Restricts the calling thread to `cpu`. Returns true on success; on failure
// returns false and, if `error` is non-null, a reason.
bool pin_current_thread(int cpu, std::string* error = nullptr);

// Allows the calling thread to run on any of `cpus`. Note: threads created
// afterwards INHERIT this mask. A thread pinned to one core that then spawns
// workers gets all of them on that single core, so widen the mask first
// (li_bench does this around its parallel build).
bool set_thread_affinity(const std::vector<int>& cpus, std::string* error = nullptr);

// CPU the calling thread is executing on right now, or -1 if unknown.
int current_cpu();

// Kernel-reported resource usage of the calling thread (Linux) or process.
// These need no special permission, so they are the fallback when hardware
// counters are unavailable.
struct ThreadUsage {
  long minor_faults = 0;          // page faults served without I/O
  long major_faults = 0;          // page faults that needed I/O
  long voluntary_switches = 0;    // thread blocked / yielded
  long involuntary_switches = 0;  // thread preempted: disturbs timing
};
ThreadUsage thread_usage();

}  // namespace learnedindex::sys
