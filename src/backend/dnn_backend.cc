// The libdnn side of Engine's runtime seam (runtime_backend.h): the vendor's runtime,
// with BCDL's CPU kernels plugged in (core/cpu_ops_loader.h).
#include <string>
#include <utility>
#include <vector>

#include "backend/runtime_backend.h"
#include "bcdl/core/status.h"
#include "core/cpu_ops_loader.h"
#include "core/sys_mem_pins.h"
#include "hobot/hb_ucp.h"

namespace bcdl {
namespace detail {

namespace {

class DnnBackend final : public EngineBackend {
 public:
  DnnBackend(const std::string& path, const std::string& model_name) {
    const char* files[] = {path.c_str()};
    check(loadHbmFiles(&packed_, files, 1), "hbDNNInitializeFromFiles", __FILE__, __LINE__);
    // Once packed_ owns a handle, any later throw must release it: the object is never
    // fully constructed, so the destructor would not run.
    try {
      const char** names = nullptr;
      int name_count = 0;
      BCDL_CHECK(hbDNNGetModelNameList(&names, &name_count, packed_));
      if (name_count <= 0) throw Error(-1, "BCDL: hbm package contains no models: " + path);
      model_name_ = model_name.empty() ? names[0] : model_name;
      BCDL_CHECK(hbDNNGetModelHandle(&dnn_, packed_, model_name_.c_str()));

      int in_count = 0, out_count = 0;
      BCDL_CHECK(hbDNNGetInputCount(&in_count, dnn_));
      BCDL_CHECK(hbDNNGetOutputCount(&out_count, dnn_));
      inputs_.resize(in_count);
      outputs_.resize(out_count);
      in_props_.resize(in_count);
      out_props_.resize(out_count);
      pins_.resize(in_count + out_count);
      for (int i = 0; i < in_count; ++i) {
        BCDL_CHECK(hbDNNGetInputTensorProperties(&in_props_[i], dnn_, i));
        inputs_[i].properties = in_props_[i];
      }
      for (int i = 0; i < out_count; ++i) {
        BCDL_CHECK(hbDNNGetOutputTensorProperties(&out_props_[i], dnn_, i));
        outputs_[i].properties = out_props_[i];
      }
    } catch (...) {
      hbDNNRelease(packed_);
      throw;
    }
  }

  ~DnnBackend() override { hbDNNRelease(packed_); }

  const char* name() const noexcept override { return "dnn"; }
  const std::string& modelName() const noexcept override { return model_name_; }
  int numInputs() const noexcept override { return static_cast<int>(inputs_.size()); }
  int numOutputs() const noexcept override { return static_cast<int>(outputs_.size()); }

  std::string inputName(int i) const override {
    const char* n = nullptr;
    BCDL_CHECK(hbDNNGetInputName(&n, dnn_, i));
    return n ? n : "";
  }
  std::string outputName(int i) const override {
    const char* n = nullptr;
    BCDL_CHECK(hbDNNGetOutputName(&n, dnn_, i));
    return n ? n : "";
  }
  hbDNNTensorProperties inputProperties(int i) const override { return in_props_[i]; }
  hbDNNTensorProperties outputProperties(int i) const override { return out_props_[i]; }

  void bindInput(int i, const SysMem& mem, uint64_t offset,
                 const std::vector<int64_t>& strides) override {
    hbDNNTensor& t = inputs_[i];
    t.sysMem.phyAddr = mem.phyAddr() + offset;
    t.sysMem.virAddr = static_cast<char*>(mem.data()) + offset;
    t.sysMem.memSize = mem.size() - offset;
    // The runtime reads the strides of every run from the tensor it is handed.
    for (size_t d = 0; d < strides.size(); ++d) t.properties.stride[d] = strides[d];
    pins_[i] = pinSysMem(mem);
  }

  void bindOutput(int i, const SysMem& mem) override {
    outputs_[i].sysMem = mem.raw();
    pins_[inputs_.size() + i] = pinSysMem(mem);
  }

  Task submit(int priority, int /*timeout_ms: Task::wait() takes it*/) override {
    Task task;
    BCDL_CHECK(hbDNNInferV2(task.addr(), outputs_.data(), inputs_.data(), dnn_));
    task.submit(priority);
    return task;
  }

 private:
  hbDNNPackedHandle_t packed_ = nullptr;
  hbDNNHandle_t dnn_ = nullptr;
  std::string model_name_;
  std::vector<hbDNNTensorProperties> in_props_, out_props_;   // as the runtime gave them
  std::vector<hbDNNTensor> inputs_, outputs_;                 // what each run is handed
  std::vector<std::shared_ptr<void>> pins_;                   // the memory they point at
};

}  // namespace

std::unique_ptr<EngineBackend> openDnn(const std::string& path, const std::string& model_name) {
  return std::make_unique<DnnBackend>(path, model_name);
}

std::vector<std::string> dnnModelNames(const std::string& path) {
  hbDNNPackedHandle_t packed = nullptr;
  const char* files[] = {path.c_str()};
  check(loadHbmFiles(&packed, files, 1), "hbDNNInitializeFromFiles", __FILE__, __LINE__);
  std::vector<std::string> out;
  try {
    const char** names = nullptr;
    int name_count = 0;
    BCDL_CHECK(hbDNNGetModelNameList(&names, &name_count, packed));
    out.reserve(static_cast<std::size_t>(name_count));
    for (int i = 0; i < name_count; ++i) out.emplace_back(names[i]);
  } catch (...) {
    hbDNNRelease(packed);
    throw;
  }
  hbDNNRelease(packed);
  return out;
}

}  // namespace detail
}  // namespace bcdl
