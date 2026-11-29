#ifndef MRA_MISC_DEVICE_WAIT_H
#define MRA_MISC_DEVICE_WAIT_H

#include <cstdlib>
#include <string>

#include <ttg.h>

namespace mra::detail {

  /**
   * Whether a device task's last wait uses ttg::device::wait_final, which resumes the task
   * (and runs its sends) on a worker thread instead of the thread managing the device.
   * MRA_TTG_WAIT_FINAL=0 uses ttg::device::wait instead.
   */
  inline bool wait_final_enabled() {
#if defined(TTG_PARSEC_HAVE_WAIT_FINAL)
    static const bool enabled = [] {
      const char* v = std::getenv("MRA_TTG_WAIT_FINAL");
      return v == nullptr || std::string(v) != "0";
    }();
    return enabled;
#else
    return false;
#endif
  }

}  // namespace mra::detail

/**
 * co_await the last device wait of a device task: ttg::device::wait_final(buffers...) if
 * enabled (see mra::detail::wait_final_enabled), ttg::device::wait(buffers...) otherwise.
 * Nothing after it may use the device (no kernels, transfers or current_stream()), and
 * the task should rarely need its sends to push data out to the host.
 */
#if defined(TTG_PARSEC_HAVE_WAIT_FINAL)
#define MRA_WAIT_FINAL(...)                                     \
  do {                                                          \
    if (mra::detail::wait_final_enabled()) {                    \
      co_await ttg::device::wait_final(__VA_ARGS__);            \
    } else {                                                    \
      co_await ttg::device::wait(__VA_ARGS__);                  \
    }                                                           \
  } while (0)
#else
#define MRA_WAIT_FINAL(...) co_await ttg::device::wait(__VA_ARGS__)
#endif

#endif  // MRA_MISC_DEVICE_WAIT_H
