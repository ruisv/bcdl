#include "bcdl/core/task.h"

#include <utility>

#include "bcdl/core/status.h"
#include "core/task_run.h"

namespace bcdl {

Task::Task() noexcept = default;

Task::Task(hbUCPTaskHandle_t handle) noexcept : handle_(handle) {}

Task::Task(std::unique_ptr<detail::TaskRun> run) noexcept : run_(std::move(run)) {}

Task::~Task() { release(); }

Task::Task(Task&& other) noexcept : handle_(other.handle_), run_(std::move(other.run_)) {
  other.handle_ = nullptr;
}

Task& Task::operator=(Task&& other) noexcept {
  if (this != &other) {
    release();
    handle_ = other.handle_;
    other.handle_ = nullptr;
    run_ = std::move(other.run_);
  }
  return *this;
}

void Task::submit(int priority) {
  if (run_) {
    run_->submit(priority);
    return;
  }
  hbUCPSchedParam sched;
  HB_UCP_INITIALIZE_SCHED_PARAM(&sched);
  sched.priority = priority;
  BCDL_CHECK(hbUCPSubmitTask(handle_, &sched));
}

void Task::wait(int timeout_ms) {
  if (run_) {
    run_->wait(timeout_ms);
    return;
  }
  BCDL_CHECK(hbUCPWaitTaskDone(handle_, timeout_ms));
}

void Task::release() noexcept {
  run_.reset();
  if (handle_) {
    hbUCPReleaseTask(handle_);
    handle_ = nullptr;
  }
}

}  // namespace bcdl
