// Internal: the runtime seam under Engine (engine.cc).
//
// An Engine runs its model on one of two runtimes:
//   bpurt — the BPU runtime BCDL and BLLM share: parses the .hbm itself and drives the BPU through
//           the board's driver library alone (bpurt_backend.cc). The default.
//   dnn   — the vendor's libdnn + hbUCP (dnn_backend.cc), with BCDL's CPU kernels
//           plugged in. Used for files bpurt refuses, or for every file when
//           BCDL_RUNTIME=dnn.
// Both see the model's tensors the way libdnn describes them (hbDNNTensorProperties),
// both read and write SysMem allocations in place, and both hand back a bcdl::Task.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bcdl/core/sys_mem.h"
#include "bcdl/core/task.h"
#include "hobot/dnn/hb_dnn.h"

namespace bcdl {
namespace detail {

/// One model as one runtime runs it.
class EngineBackend {
 public:
  virtual ~EngineBackend() = default;

  virtual const char* name() const noexcept = 0;   ///< "bpurt" or "dnn"
  virtual const std::string& modelName() const noexcept = 0;
  virtual int numInputs() const noexcept = 0;
  virtual int numOutputs() const noexcept = 0;
  virtual std::string inputName(int i) const = 0;
  virtual std::string outputName(int i) const = 0;
  /// As libdnn describes the tensor: strides given at run time are -1. Scale pointers
  /// stay valid for the backend's lifetime.
  virtual hbDNNTensorProperties inputProperties(int i) const = 0;
  virtual hbDNNTensorProperties outputProperties(int i) const = 0;

  /// From the next submit() on, read input i from `mem` at `offset`, laid out with
  /// `strides` (bytes, outermost first, every one resolved). The allocation is kept
  /// alive while bound.
  virtual void bindInput(int i, const SysMem& mem, uint64_t offset,
                         const std::vector<int64_t>& strides) = 0;
  /// Write output i into `mem` (from its start, in the tensor's own layout).
  virtual void bindOutput(int i, const SysMem& mem) = 0;

  /// Start one run at a hobot UCP priority. Inputs are clean; the caller invalidates the
  /// outputs after the Task's wait(). `timeout_ms` is the caller's limit for the run (0:
  /// none given); libdnn applies it in Task::wait(), bpurt from here on, per BPU segment.
  virtual Task submit(int priority, int timeout_ms) = 0;
};

/// What BCDL_RUNTIME asks for. Throws Error for a value it does not know.
enum class RuntimeChoice { kAuto, kBpurt, kDnn };
RuntimeChoice runtimeChoice();

std::unique_ptr<EngineBackend> openDnn(const std::string& path, const std::string& model_name);
std::vector<std::string> dnnModelNames(const std::string& path);

/// nullptr, with `why` set, when bpurt cannot run that graph of the file (or cannot read
/// the file at all). Other failures — no such model, a failed load — throw.
std::unique_ptr<EngineBackend> openBpurt(const std::string& path, const std::string& model_name,
                                         std::string* why);
/// false, with `why` set, when bpurt cannot read the file.
bool bpurtModelNames(const std::string& path, std::vector<std::string>* names, std::string* why);

}  // namespace detail
}  // namespace bcdl
