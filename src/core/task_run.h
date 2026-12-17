// Internal: the bpurt form of bcdl::Task (include/bcdl/core/task.h).
#pragma once

namespace bcdl {
namespace detail {

/// One model run that Task::submit() starts and Task::wait() finishes. The destructor
/// must finish a run that was submitted and not waited for, and must not throw.
class TaskRun {
 public:
  virtual ~TaskRun() = default;
  virtual void submit(int ucp_priority) = 0;
  virtual void wait(int timeout_ms) = 0;
};

}  // namespace detail
}  // namespace bcdl
