// The bpurt side of Engine's runtime seam (runtime_backend.h): the BPU runtime BCDL and BLLM share,
// which reads the .hbm itself and drives the BPU through the board's driver library
// alone. Tensor descriptions come back in libdnn's form (bpurt/dnn_compat.h), and the
// Engine's SysMem buffers are used in place (core/sys_mem_pins.h), so everything above
// this file is the same for both runtimes.
#include <bpurt/dnn_compat.h>
#include <bpurt/runtime.h>

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <string>
#include <utility>
#include <vector>

#include "backend/runtime_backend.h"
#include "bcdl/core/status.h"
#include "core/sys_mem_pins.h"
#include "core/task_run.h"

namespace bcdl {
namespace detail {

namespace {

// bpurt reports failures as bpurt::Error; callers of BCDL catch bcdl::Error.
template <class F>
auto guarded(F&& f) -> decltype(f()) {
  try {
    return f();
  } catch (const bpurt::Error& e) {
    throw Error(-1, std::string("BCDL (bpurt): ") + e.what());
  }
}

std::string joined(const std::vector<std::string>& v) {
  std::string s;
  for (const auto& x : v) s += (s.empty() ? "" : "; ") + x;
  return s;
}

bool runTimeStrides(const bpurt::TensorInfo& t) {
  for (int64_t s : t.strides)
    if (s < 0) return true;
  return false;
}

// BCDL_CPU_OPS_THREADS sets the cores the CPU parts of a model use on either runtime,
// read as the libdnn plugin reads it (src/cpu_ops/plugin.cc). 0 leaves it to bpurt
// (BPURT_CPU_THREADS, else by core count, with the plugin's defaults).
int cpuThreads() {
  const char* v = std::getenv("BCDL_CPU_OPS_THREADS");
  const int n = v ? std::atoi(v) : 0;
  return n >= 1 ? std::min(n, 16) : 0;
}

// Task::submit / wait for a run of one graph.
class GraphRun final : public TaskRun {
 public:
  GraphRun(bpurt::Graph& g, int timeout_ms) : g_(g), timeout_ms_(timeout_ms > 0 ? timeout_ms : 0) {}
  ~GraphRun() override {
    if (pending_) {
      try {
        g_.wait();
      } catch (...) {
      }
    }
  }
  void submit(int ucp_priority) override {
    if (pending_) throw Error(-1, "BCDL: task submitted twice");
    guarded([&] {
      g_.setPriority(bpurt::priorityFromUcp(ucp_priority));
      bpurt::RunOptions o;
      o.clean_inputs = false;        // Engine cleaned them when it wrote them
      o.invalidate_outputs = false;  // Engine invalidates them after wait()
      o.timeout_ms = timeout_ms_;     // per BPU segment; 0: the graph's 60 s
      g_.submit(o);
    });
    pending_ = true;
  }
  // The run's limit was given when it started (RunOptions::timeout_ms): bpurt bounds each
  // BPU segment, and the wait itself cannot be shortened afterwards.
  void wait(int /*timeout_ms*/) override {
    if (!pending_) throw Error(-1, "BCDL: task waited for before it was submitted");
    pending_ = false;
    guarded([&] { g_.wait(); });
  }

 private:
  bpurt::Graph& g_;
  int timeout_ms_;
  bool pending_ = false;
};

class BpurtBackend final : public EngineBackend {
 public:
  BpurtBackend(std::shared_ptr<bpurt::Model> model, const std::string& graph)
      : model_(std::move(model)), model_name_(graph) {
    guarded([&] {
      bpurt::GraphOptions o;
      o.cpu_threads = cpuThreads();
      graph_ = std::make_unique<bpurt::Graph>(model_, graph, o);
      in_props_.resize(graph_->numInputs());
      out_props_.resize(graph_->numOutputs());
      for (size_t i = 0; i < in_props_.size(); ++i)
        bpurt::fillDnnProperties(graph_->input(i), &in_props_[i]);
      for (size_t i = 0; i < out_props_.size(); ++i)
        bpurt::fillDnnProperties(graph_->output(i), &out_props_[i]);
    });
  }
  // The graph goes before the model it runs.
  ~BpurtBackend() override { graph_.reset(); }

  const char* name() const noexcept override { return "bpurt"; }
  const std::string& modelName() const noexcept override { return model_name_; }
  int numInputs() const noexcept override { return static_cast<int>(in_props_.size()); }
  int numOutputs() const noexcept override { return static_cast<int>(out_props_.size()); }
  std::string inputName(int i) const override { return graph_->input(i).name; }
  std::string outputName(int i) const override { return graph_->output(i).name; }
  hbDNNTensorProperties inputProperties(int i) const override { return in_props_[i]; }
  hbDNNTensorProperties outputProperties(int i) const override { return out_props_[i]; }

  void bindInput(int i, const SysMem& mem, uint64_t offset,
                 const std::vector<int64_t>& strides) override {
    std::shared_ptr<bpurt::Buffer> b = bpuBuffer(mem);
    guarded([&] {
      const bpurt::TensorInfo& t = graph_->input(i);
      if (runTimeStrides(t)) {
        graph_->setInputStrides(i, strides);
      } else if (strides != t.strides) {
        throw Error(-1, "BCDL: input " + t.name + " has strides fixed by the model");
      }
      graph_->bindInput(i, std::move(b), offset);
    });
  }

  void bindOutput(int i, const SysMem& mem) override {
    std::shared_ptr<bpurt::Buffer> b = bpuBuffer(mem);
    guarded([&] { graph_->bindOutput(i, std::move(b), 0); });
  }

  Task submit(int priority, int timeout_ms) override {
    Task t(std::unique_ptr<TaskRun>(new GraphRun(*graph_, timeout_ms)));
    t.submit(priority);
    return t;
  }

 private:
  std::shared_ptr<bpurt::Model> model_;
  std::unique_ptr<bpurt::Graph> graph_;
  std::string model_name_;
  std::vector<hbDNNTensorProperties> in_props_, out_props_;   // scales point into graph_
};

}  // namespace

std::unique_ptr<EngineBackend> openBpurt(const std::string& path, const std::string& model_name,
                                         std::string* why) {
  // Decide from the file alone, before any BPU memory is taken.
  std::vector<bpurt::GraphInfo> graphs;
  try {
    graphs = bpurt::Model::describe(path);
  } catch (const std::exception& e) {
    *why = e.what();
    return nullptr;
  }
  if (graphs.empty()) {
    *why = "the file holds no graph bpurt can read";
    return nullptr;
  }
  const bpurt::GraphInfo* g = &graphs[0];
  if (!model_name.empty()) {
    g = nullptr;
    std::string names;
    for (const auto& x : graphs) {
      names += (names.empty() ? "" : ", ") + x.name;
      if (x.name == model_name) g = &x;
    }
    if (!g) throw Error(-1, "BCDL: " + path + " has no model named '" + model_name + "' (it has: " + names + ")");
  }
  if (!g->unsupported.empty()) {
    *why = "graph " + g->name + ": " + joined(g->unsupported);
    return nullptr;
  }
  const std::string graph = g->name;
  std::shared_ptr<bpurt::Model> model = guarded([&] { return bpurt::Model::open(path); });
  return std::make_unique<BpurtBackend>(std::move(model), graph);
}

bool bpurtModelNames(const std::string& path, std::vector<std::string>* names, std::string* why) {
  try {
    for (const auto& g : bpurt::Model::describe(path)) names->push_back(g.name);
  } catch (const std::exception& e) {
    *why = e.what();
    return false;
  }
  return true;
}

}  // namespace detail
}  // namespace bcdl
