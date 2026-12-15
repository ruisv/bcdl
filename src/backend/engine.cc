#include "bcdl/backend/engine.h"

#include <cstring>
#include <stdexcept>

#include "bcdl/core/status.h"
#include "bcdl/core/task.h"
#include "core/cpu_ops_loader.h"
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
}  // namespace

std::vector<std::string> Engine::modelNames(const std::string& hbm_path) {
  hbDNNPackedHandle_t packed = nullptr;
  const char* files[] = {hbm_path.c_str()};
  detail::check(detail::loadHbmFiles(&packed, files, 1), "hbDNNInitializeFromFiles", __FILE__,
                __LINE__);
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

Engine::Engine(const std::string& hbm_path, const std::string& model_name) {
  const char* files[] = {hbm_path.c_str()};
  detail::check(detail::loadHbmFiles(&packed_, files, 1), "hbDNNInitializeFromFiles", __FILE__,
                __LINE__);

  // Once packed_ owns a handle, any later throw must release it — the object is
  // never fully constructed, so ~Engine() would not run (handle/device leak).
  try {
    // Resolve which model in the package to run.
    const char** names = nullptr;
    int name_count = 0;
    BCDL_CHECK(hbDNNGetModelNameList(&names, &name_count, packed_));
    if (name_count <= 0) {
      throw Error(-1, "BCDL: hbm package contains no models: " + hbm_path);
    }
    model_name_ = model_name.empty() ? names[0] : model_name;
    BCDL_CHECK(hbDNNGetModelHandle(&dnn_, packed_, model_name_.c_str()));

    allocTensors();
  } catch (...) {
    hbDNNRelease(packed_);
    packed_ = nullptr;
    throw;
  }
}

Engine::~Engine() {
  // SysMem members free their device buffers first (declared after, destroyed before).
  if (packed_) {
    hbDNNRelease(packed_);
    packed_ = nullptr;
  }
}

std::string Engine::inputName(int i) const {
  checkInput(i);
  const char* n = nullptr;
  BCDL_CHECK(hbDNNGetInputName(&n, dnn_, i));
  return n ? n : "";
}

std::string Engine::outputName(int i) const {
  checkOutput(i);
  const char* n = nullptr;
  BCDL_CHECK(hbDNNGetOutputName(&n, dnn_, i));
  return n ? n : "";
}

void Engine::allocTensors() {
  int in_count = 0, out_count = 0;
  BCDL_CHECK(hbDNNGetInputCount(&in_count, dnn_));
  BCDL_CHECK(hbDNNGetOutputCount(&out_count, dnn_));

  inputs_.resize(in_count);
  outputs_.resize(out_count);
  input_mem_.reserve(in_count);
  output_mem_.reserve(out_count);

  for (int i = 0; i < in_count; ++i) {
    auto& p = inputs_[i].properties;
    BCDL_CHECK(hbDNNGetInputTensorProperties(&p, dnn_, i));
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
    input_mem_.emplace_back(bytes, /*cached=*/true);
    inputs_[i].sysMem = input_mem_[i].raw();
  }
  for (int i = 0; i < out_count; ++i) {
    BCDL_CHECK(hbDNNGetOutputTensorProperties(&outputs_[i].properties, dnn_, i));
    output_mem_.emplace_back(static_cast<uint64_t>(outputs_[i].properties.alignedByteSize),
                             /*cached=*/true);
    outputs_[i].sysMem = output_mem_[i].raw();
  }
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
  const auto& p = inputs_[i].properties;
  std::size_t n = elemSize(p.tensorType);
  for (int d = 0; d < p.validShape.numDimensions; ++d) {
    n *= static_cast<std::size_t>(p.validShape.dimensionSize[d]);
  }
  return n;
}

std::vector<std::int64_t> Engine::inputStride(int i) const {
  checkInput(i);
  const auto& p = inputs_[i].properties;
  return {p.stride, p.stride + p.validShape.numDimensions};
}

std::vector<std::int64_t> Engine::outputStride(int i) const {
  checkOutput(i);
  const auto& p = outputs_[i].properties;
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
  const std::size_t device_bytes = input_mem_[i].size();
  const std::size_t packed_bytes = inputPackedBytes(i);

  if (bytes == device_bytes) {
    // Already in the device layout (the common case — most RDK models are packed).
    std::memcpy(input_mem_[i].data(), data, bytes);
  } else if (bytes == packed_bytes) {
    // Packed host array into a padded device buffer. Zero first: the pad columns
    // are never written, and BPU reads them.
    const auto& p = inputs_[i].properties;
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
  const auto& p = outputs_[i].properties;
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
  const auto& p = outputs_[i].properties;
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

void Engine::infer(int timeout_ms) {
  Task task;
  BCDL_CHECK(hbDNNInferV2(task.addr(), outputs_.data(), inputs_.data(), dnn_));
  task.submit();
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
