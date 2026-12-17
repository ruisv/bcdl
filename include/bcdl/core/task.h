#pragma once

#include <memory>

#include "hobot/hb_ucp.h"

namespace bcdl {

namespace detail {
class TaskRun;  // a model run on the BPU runtime BCDL and BLLM share (internal)
}

/// RAII wrapper over one unit of device work: an hbUCPTaskHandle_t — the task type
/// returned by hbDNNInferV2 and every hbVP codec / preprocessing op — or a model run
/// on the BPU runtime BCDL and BLLM share (bpurt), which Engine creates. Submit it, wait for
/// completion, release; the calls are the same for both.
///
/// Typical use:
///   Task t;
///   hbDNNInferV2(t.addr(), outputs, inputs, dnn);  // fills the handle
///   t.submit();
///   t.wait();                                       // blocks
class Task {
 public:
  Task() noexcept;
  explicit Task(hbUCPTaskHandle_t handle) noexcept;
  /// A model run on bpurt (internal: Engine makes these).
  explicit Task(std::unique_ptr<detail::TaskRun> run) noexcept;
  ~Task();

  Task(const Task&) = delete;
  Task& operator=(const Task&) = delete;
  Task(Task&& other) noexcept;
  Task& operator=(Task&& other) noexcept;

  /// Address to pass to producers that fill the handle (hbDNNInferV2, hbVP*...).
  hbUCPTaskHandle_t* addr() noexcept { return &handle_; }
  /// The UCP handle; nullptr for a bpurt run.
  hbUCPTaskHandle_t get() const noexcept { return handle_; }
  bool valid() const noexcept { return handle_ != nullptr || run_ != nullptr; }

  /// Enqueue. `priority` is a hobot UCP priority (0..255, larger first); a bpurt run
  /// maps it the way libdnn hands it to the driver (255 and 254 above the rest).
  void submit(int priority = HB_UCP_PRIORITY_LOWEST);
  /// Block until done. timeout_ms == 0 blocks indefinitely (UCP convention). A bpurt
  /// run took its limit when it was started (Engine::infer passes its timeout_ms
  /// then) and bounds each BPU segment of the model by it; the argument here is not
  /// used for one.
  void wait(int timeout_ms = 0);

  /// Free the handle now (also done by the destructor). A bpurt run that was
  /// submitted and not waited for is waited for first.
  void release() noexcept;

 private:
  hbUCPTaskHandle_t handle_ = nullptr;
  std::unique_ptr<detail::TaskRun> run_;
};

}  // namespace bcdl
