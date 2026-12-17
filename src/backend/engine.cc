#include "bcdl/backend/engine.h"

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <utility>

#include "backend/runtime_backend.h"
#include "bcdl/core/status.h"
#include "bcdl/core/task.h"
#include "hobot/hb_ucp.h"

namespace bcdl {

namespace {
// Alignment for the dynamic (-1) input strides resolved below. The runtime checks
// each one and rejects a misaligned stride at infer time: S100/S100P accept a
// multiple of 32, S600 requires a multiple of 64. A multiple of 64 satisfies
// both, so one value serves the whole S-series. It only changes the layout for
// rows that are not already a multiple of 64 bytes (a 224-wide NV12 plane pads
// to 256), and setInput() scatters a packed array into that padding.
constexpr int64_t kBpuStrideAlign = 64;
inline int64_t alignUp(int64_t v, int64_t a) { return (v + (a - 1)) & ~(a - 1); }

bool hasRunTimeStrides(const hbDNNTensorProperties& p) {
  for (int d = 0; d < p.validShape.numDimensions; ++d)
    if (p.stride[d] < 0) return true;
  return false;
}

// One line per file and graph per process: an application that builds the same
// Engine many times should not repeat it.
void logFallback(const std::string& path, const std::string& why) {
  static auto* m = new std::mutex;
  static auto* seen = new std::set<std::string>;
  std::lock_guard<std::mutex> l(*m);
  if (!seen->insert(path + '\n' + why).second) return;
  std::fprintf(stderr, "bcdl: %s runs on libdnn, bpurt cannot run it: %s\n", path.c_str(),
               why.c_str());
}

void requireReadable(const std::string& path) {
  if (access(path.c_str(), R_OK) != 0) {
    throw Error(-1, "BCDL: cannot read model file " + path + ": " + std::strerror(errno));
  }
}
}  // namespace

namespace detail {
RuntimeChoice runtimeChoice() {
  const char* v = std::getenv("BCDL_RUNTIME");
  if (v == nullptr || *v == '\0' || std::strcmp(v, "auto") == 0) return RuntimeChoice::kAuto;
  if (std::strcmp(v, "bpurt") == 0) return RuntimeChoice::kBpurt;
  if (std::strcmp(v, "dnn") == 0) return RuntimeChoice::kDnn;
  throw Error(-1, std::string("BCDL: BCDL_RUNTIME=") + v + " is not one of dnn, bpurt, auto");
}
}  // namespace detail

std::vector<std::string> Engine::modelNames(const std::string& hbm_path) {
  requireReadable(hbm_path);
  if (detail::runtimeChoice() != detail::RuntimeChoice::kDnn) {
    std::vector<std::string> names;
    std::string why;
    if (detail::bpurtModelNames(hbm_path, &names, &why)) return names;
  }
  return detail::dnnModelNames(hbm_path);
}

Engine::Engine(const std::string& hbm_path, const std::string& model_name) {
  requireReadable(hbm_path);
  const detail::RuntimeChoice choice = detail::runtimeChoice();
  if (choice != detail::RuntimeChoice::kDnn) {
    std::string why;
    backend_ = detail::openBpurt(hbm_path, model_name, &why);
    if (!backend_) {
      if (choice == detail::RuntimeChoice::kBpurt) {
        throw Error(-1, "BCDL: BCDL_RUNTIME=bpurt, but bpurt cannot run " + hbm_path + ": " + why);
      }
      logFallback(hbm_path, why);
    }
  }
  if (!backend_) backend_ = detail::openDnn(hbm_path, model_name);
  runtime_ = backend_->name();
  model_name_ = backend_->modelName();
  allocTensors();
}

// backend_ is declared last, so it is released first, before the buffers it uses.
Engine::~Engine() = default;

std::string Engine::inputName(int i) const {
  checkInput(i);
  return backend_->inputName(i);
}

std::string Engine::outputName(int i) const {
  checkOutput(i);
  return backend_->outputName(i);
}

void Engine::allocTensors() {
  const int in_count = backend_->numInputs();
  const int out_count = backend_->numOutputs();

  in_props_.resize(in_count);
  out_props_.resize(out_count);
  input_mem_.reserve(in_count);
  output_mem_.reserve(out_count);
  bound_.assign(in_count, 0);
  elsewhere_.assign(in_count, 0);

  for (int i = 0; i < in_count; ++i) {
    auto& p = in_props_[i];
    p = backend_->inputProperties(i);
    // Input alignedByteSize/stride are dynamic (-1). Resolve byte strides from
    // innermost to outermost (BPU-aligned), then size = stride[0] * dim[0].
    const int nd = p.validShape.numDimensions;
    if (nd > 0 && p.stride[nd - 1] == -1) {
      p.stride[nd - 1] = static_cast<int64_t>(elemSize(p.tensorType));
    }
    for (int d = nd - 2; d >= 0; --d) {
      if (p.stride[d] == -1) {
        p.stride[d] = alignUp(p.stride[d + 1] * p.validShape.dimensionSize[d + 1],
                              kBpuStrideAlign);
      }
    }
    const uint64_t bytes =
        nd > 0 ? static_cast<uint64_t>(p.stride[0] * p.validShape.dimensionSize[0]) : 0;
    in_bytes_.push_back(bytes);
    // Some inputs declare an aligned size past their last element (a [1] s32 takes
    // 128 bytes, a [1,72] f32 384); the runtime may read that far. Allocate it, and
    // zero it so what lies beyond the data is the same on every run.
    input_mem_.emplace_back(std::max<uint64_t>(bytes, requiredBytes(i, ownStrides(i))),
                            /*cached=*/true);
    std::memset(input_mem_[i].data(), 0, input_mem_[i].size());
    input_mem_[i].cleanCache();
    backend_->bindInput(i, input_mem_[i], 0, ownStrides(i));
  }
  for (int i = 0; i < out_count; ++i) {
    out_props_[i] = backend_->outputProperties(i);
    output_mem_.emplace_back(static_cast<uint64_t>(out_props_[i].alignedByteSize),
                             /*cached=*/true);
    backend_->bindOutput(i, output_mem_[i]);
  }
}

// What memory bound to input i must hold from its start: the strides' extent, and for
// an input whose strides the model fixes, at least the size the model declares.
std::uint64_t Engine::requiredBytes(int i, const std::vector<std::int64_t>& strides) const {
  const auto& p = in_props_[i];
  std::uint64_t n = static_cast<std::uint64_t>(strides[0]) *
                    static_cast<std::uint64_t>(p.validShape.dimensionSize[0]);
  if (p.alignedByteSize > 0) n = std::max<std::uint64_t>(n, static_cast<std::uint64_t>(p.alignedByteSize));
  return n;
}

std::vector<std::int64_t> Engine::ownStrides(int i) const {
  const auto& p = in_props_[i];
  return {p.stride, p.stride + p.validShape.numDimensions};
}

void Engine::checkInput(int i) const {
  if (i < 0 || i >= numInputs()) {
    throw Error(-1, "BCDL: input index " + std::to_string(i) + " out of range [0, " +
                        std::to_string(numInputs()) + ")");
  }
}

void Engine::checkOutput(int i) const {
  if (i < 0 || i >= numOutputs()) {
    throw Error(-1, "BCDL: output index " + std::to_string(i) + " out of range [0, " +
                        std::to_string(numOutputs()) + ")");
  }
}

std::size_t Engine::inputPackedBytes(int i) const {
  checkInput(i);
  const auto& p = in_props_[i];
  std::size_t n = elemSize(p.tensorType);
  for (int d = 0; d < p.validShape.numDimensions; ++d) {
    n *= static_cast<std::size_t>(p.validShape.dimensionSize[d]);
  }
  return n;
}

std::vector<std::int64_t> Engine::inputStride(int i) const {
  checkInput(i);
  const auto& p = in_props_[i];
  return {p.stride, p.stride + p.validShape.numDimensions};
}

std::vector<std::int64_t> Engine::outputStride(int i) const {
  checkOutput(i);
  const auto& p = out_props_[i];
  return {p.stride, p.stride + p.validShape.numDimensions};
}

namespace {
/// Scatter a packed row-major array into a strided device buffer. Walks the
/// outer dims recursively and memcpy's each innermost row, which is contiguous
/// in both layouts (guaranteed by the caller's stride[nd-1] == elemSize check).
void scatterStrided(uint8_t* dst, const uint8_t* src, const hbDNNTensorProperties& p, int dim,
                    std::size_t row_bytes) {
  const int nd = p.validShape.numDimensions;
  if (dim == nd - 1) {
    std::memcpy(dst, src, row_bytes);
    return;
  }
  // Packed source advances by the sub-block size; the device by its stride.
  std::size_t src_step = row_bytes;
  for (int d = dim + 1; d < nd - 1; ++d) {
    src_step *= static_cast<std::size_t>(p.validShape.dimensionSize[d]);
  }
  for (int k = 0; k < p.validShape.dimensionSize[dim]; ++k) {
    scatterStrided(dst + static_cast<std::size_t>(p.stride[dim]) * k, src + src_step * k, p,
                   dim + 1, row_bytes);
  }
}

/// The inverse: gather a strided device buffer into a packed row-major array.
void gatherStrided(uint8_t* dst, const uint8_t* src, const hbDNNTensorProperties& p, int dim,
                   std::size_t row_bytes) {
  const int nd = p.validShape.numDimensions;
  if (dim == nd - 1) {
    std::memcpy(dst, src, row_bytes);
    return;
  }
  std::size_t dst_step = row_bytes;
  for (int d = dim + 1; d < nd - 1; ++d) {
    dst_step *= static_cast<std::size_t>(p.validShape.dimensionSize[d]);
  }
  for (int k = 0; k < p.validShape.dimensionSize[dim]; ++k) {
    gatherStrided(dst + dst_step * k, src + static_cast<std::size_t>(p.stride[dim]) * k, p,
                  dim + 1, row_bytes);
  }
}
}  // namespace

void Engine::setInput(int i, const void* data, std::size_t bytes) {
  checkInput(i);
  bound_[i] = 0;  // back to the Engine's own buffer, which this fills
  const std::size_t device_bytes = in_bytes_[i];
  const std::size_t packed_bytes = inputPackedBytes(i);

  if (bytes == device_bytes) {
    // Already in the device layout (the common case — most RDK models are packed).
    std::memcpy(input_mem_[i].data(), data, bytes);
  } else if (bytes == packed_bytes) {
    // Packed host array into a padded device buffer. Zero first: the pad columns
    // are never written, and BPU reads them.
    const auto& p = in_props_[i];
    const int nd = p.validShape.numDimensions;
    const std::size_t elem = elemSize(p.tensorType);
    if (nd < 1 || static_cast<std::size_t>(p.stride[nd - 1]) != elem) {
      throw Error(-1, "BCDL: input " + std::to_string(i) +
                          " has a non-contiguous innermost stride; feed it in the device "
                          "layout (inputBytes()) instead");
    }
    const std::size_t row_bytes = elem * static_cast<std::size_t>(p.validShape.dimensionSize[nd - 1]);
    std::memset(input_mem_[i].data(), 0, device_bytes);
    scatterStrided(static_cast<uint8_t*>(input_mem_[i].data()), static_cast<const uint8_t*>(data),
                   p, 0, row_bytes);
  } else {
    throw Error(-1, "BCDL: input " + std::to_string(i) + " size mismatch: got " +
                        std::to_string(bytes) + ", expected " + std::to_string(packed_bytes) +
                        " (packed) or " + std::to_string(device_bytes) + " (device layout)");
  }
  input_mem_[i].cleanCache();
}

std::size_t Engine::outputPackedBytes(int i) const {
  checkOutput(i);
  const auto& p = out_props_[i];
  std::size_t n = elemSize(p.tensorType);
  for (int d = 0; d < p.validShape.numDimensions; ++d) {
    n *= static_cast<std::size_t>(p.validShape.dimensionSize[d]);
  }
  return n;
}

void Engine::copyOutput(int i, void* dst, std::size_t bytes) const {
  checkOutput(i);
  const std::size_t packed_bytes = outputPackedBytes(i);
  if (bytes != packed_bytes) {
    throw Error(-1, "BCDL: output " + std::to_string(i) + " destination is " +
                        std::to_string(bytes) + " bytes, expected " +
                        std::to_string(packed_bytes) + " (packed)");
  }
  const auto& p = out_props_[i];
  const int nd = p.validShape.numDimensions;
  const std::size_t elem = elemSize(p.tensorType);
  if (nd < 1 || static_cast<std::size_t>(p.stride[nd - 1]) != elem) {
    throw Error(-1, "BCDL: output " + std::to_string(i) +
                        " has a non-contiguous innermost stride; read it through "
                        "outputAsFloat() instead");
  }
  if (packed_bytes == output_mem_[i].size()) {  // no padding: one memcpy
    std::memcpy(dst, output_mem_[i].data(), packed_bytes);
    return;
  }
  const std::size_t row_bytes = elem * static_cast<std::size_t>(p.validShape.dimensionSize[nd - 1]);
  gatherStrided(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(output_mem_[i].data()), p,
                0, row_bytes);
}

void Engine::bindInput(int i, const SysMem& mem, std::uint64_t offset,
                       const std::vector<std::int64_t>& strides) {
  checkInput(i);
  if (!mem.valid()) throw Error(-1, "BCDL: bindInput: empty SysMem");
  const auto& own = in_props_[i];
  const int nd = own.validShape.numDimensions;
  const std::vector<std::int64_t> st = strides.empty() ? ownStrides(i) : strides;
  const std::string what = "BCDL: bindInput: input " + std::to_string(i) + " ";
  if (static_cast<int>(st.size()) != nd || nd < 1) {
    throw Error(-1, what + "takes " + std::to_string(nd) + " strides, got " +
                        std::to_string(st.size()));
  }
  const hbDNNTensorProperties model = backend_->inputProperties(i);
  if (hasRunTimeStrides(model)) {
    if (st[nd - 1] != own.stride[nd - 1]) {
      throw Error(-1, what + "needs innermost stride " + std::to_string(own.stride[nd - 1]));
    }
    for (int d = 0; d < nd - 1; ++d) {
      if (model.stride[d] >= 0) {  // fixed by the model even here
        if (st[d] != model.stride[d]) {
          throw Error(-1, what + "stride of dimension " + std::to_string(d) +
                              " is fixed at " + std::to_string(model.stride[d]));
        }
        continue;
      }
      const std::int64_t inner = st[d + 1] * own.validShape.dimensionSize[d + 1];
      if (st[d] % kBpuStrideAlign != 0 || st[d] < inner) {
        throw Error(-1, what + "stride " + std::to_string(st[d]) + " of dimension " +
                            std::to_string(d) + " must be a multiple of 64 and at least " +
                            std::to_string(inner));
      }
    }
    if ((mem.phyAddr() + offset) % kBpuStrideAlign != 0) {
      throw Error(-1, what + "must start on a 64-byte boundary");
    }
  } else if (st != ownStrides(i)) {
    throw Error(-1, what + "has strides fixed by the model");
  }
  const std::uint64_t bytes = requiredBytes(i, st);
  if (offset > mem.size() || bytes > mem.size() - offset) {
    throw Error(-1, what + "needs " + std::to_string(bytes) + " bytes from offset " +
                        std::to_string(offset) + ", the SysMem holds " +
                        std::to_string(mem.size()));
  }
  // The CPU may have written it; the BPU reads memory, not caches.
  if (mem.cached()) {
    hbUCPSysMem r{};
    r.phyAddr = mem.phyAddr() + offset;
    r.virAddr = static_cast<char*>(mem.data()) + offset;
    r.memSize = bytes;
    BCDL_CHECK(hbUCPMemFlush(&r, HB_SYS_MEM_CACHE_CLEAN));
  }
  try {
    backend_->bindInput(i, mem, offset, st);
  } catch (...) {
    // The runtime refused part way (strides taken, the buffer not): put input i back on
    // the Engine's own buffer, so the next infer() is the one it would have been.
    try {
      backend_->bindInput(i, input_mem_[i], 0, ownStrides(i));
      elsewhere_[i] = 0;
    } catch (...) {
    }
    bound_[i] = 0;
    throw;
  }
  bound_[i] = 1;
  elsewhere_[i] = 1;
}

void Engine::infer(int timeout_ms) {
  // Inputs bound to a caller's memory for an earlier run go back to the Engine's own.
  for (int i = 0; i < numInputs(); ++i) {
    if (elsewhere_[i] && !bound_[i]) {
      backend_->bindInput(i, input_mem_[i], 0, ownStrides(i));
      elsewhere_[i] = 0;
    }
  }
  // A binding holds for one run, whether or not that run succeeds.
  struct Unbind {
    std::vector<unsigned char>& b;
    ~Unbind() { std::fill(b.begin(), b.end(), 0); }
  } unbind{bound_};

  Task task = backend_->submit(HB_UCP_PRIORITY_LOWEST, timeout_ms);
  task.wait(timeout_ms);
  // Device wrote the outputs; drop stale CPU cache lines before anyone reads.
  for (const auto& m : output_mem_) m.invalidateCache();
}

std::vector<int> Engine::shapeOf(const hbDNNTensorProperties& p) {
  std::vector<int> dims;
  dims.reserve(p.validShape.numDimensions);
  for (int d = 0; d < p.validShape.numDimensions; ++d) {
    dims.push_back(p.validShape.dimensionSize[d]);
  }
  return dims;
}

std::size_t Engine::elemSize(int tensor_type) {
  switch (tensor_type) {
    case HB_DNN_TENSOR_TYPE_S4:
    case HB_DNN_TENSOR_TYPE_U4:
      return 1;  // sub-byte; caller must handle packing
    case HB_DNN_TENSOR_TYPE_S8:
    case HB_DNN_TENSOR_TYPE_U8:
    case HB_DNN_TENSOR_TYPE_BOOL8:
      return 1;
    case HB_DNN_TENSOR_TYPE_F16:
    case HB_DNN_TENSOR_TYPE_S16:
    case HB_DNN_TENSOR_TYPE_U16:
      return 2;
    case HB_DNN_TENSOR_TYPE_F32:
    case HB_DNN_TENSOR_TYPE_S32:
    case HB_DNN_TENSOR_TYPE_U32:
      return 4;
    case HB_DNN_TENSOR_TYPE_F64:
    case HB_DNN_TENSOR_TYPE_S64:
    case HB_DNN_TENSOR_TYPE_U64:
      return 8;
    default:
      return 0;
  }
}

}  // namespace bcdl
