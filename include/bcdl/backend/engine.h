#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bcdl/core/sys_mem.h"
#include "hobot/dnn/hb_dnn.h"

namespace bcdl {

namespace detail {
class EngineBackend;  // the runtime under an Engine (internal)
}

/// Loads a compiled `.hbm` model and runs BPU inference.
///
/// Two runtimes can run the model; everything below is the same for both:
///   - "bpurt": the BPU runtime BCDL and BLLM share, which reads the .hbm itself and drives the
///     BPU through the board's driver library alone. The default.
///   - "dnn": the vendor's libdnn + hbUCP, with BCDL's CPU kernels plugged in.
/// A file bpurt cannot run (runtime() says which was taken) runs on libdnn, with
/// one line on stderr giving the reason. The environment variable BCDL_RUNTIME,
/// read whenever an Engine is created, overrides this: `dnn` runs every model on
/// libdnn, `bpurt` refuses to fall back (the constructor throws instead).
///
/// Tensor buffers (one SysMem per input/output) are allocated once at
/// construction from the model's tensor properties, then reused every infer()
/// — no per-frame allocation. Cache coherency is handled internally:
/// setInput() cleans, infer() invalidates outputs before they are read.
class Engine {
 public:
  /// Load `hbm_path`. If the package holds multiple models, pick `model_name`
  /// (empty => first model).
  explicit Engine(const std::string& hbm_path, const std::string& model_name = "");
  ~Engine();

  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  const std::string& modelName() const noexcept { return model_name_; }

  /// The runtime this Engine's model runs on: "bpurt" or "dnn" (see above).
  const std::string& runtime() const noexcept { return runtime_; }

  /// Every model name packed into `hbm_path`, without building an Engine.
  ///
  /// A `.hbm` is a PACKAGE and may hold several models — the official SigLIP
  /// encoders, for instance, expose a global-embedding submodel and a patch-
  /// feature submodel from one file. The constructor's `model_name` selects one
  /// (empty = the first), but there was no way to find out what to pass short of
  /// running `hrt_model_exec model_info` by hand. This is that.
  static std::vector<std::string> modelNames(const std::string& hbm_path);

  int numInputs() const noexcept { return static_cast<int>(in_props_.size()); }
  int numOutputs() const noexcept { return static_cast<int>(out_props_.size()); }

  /// Tensor names as compiled into the model (the ONNX input/output names).
  std::string inputName(int i) const;
  std::string outputName(int i) const;

  // Every index below is range-checked (throws bcdl::Error). These accessors are
  // re-exported straight to Python, where an out-of-range index used to build a
  // bytes object over a garbage pointer and take the interpreter down with it.
  // The properties are libdnn's description of each tensor, whichever runtime runs it.
  const hbDNNTensorProperties& inputProperties(int i) const {
    checkInput(i);
    return in_props_[i];
  }
  const hbDNNTensorProperties& outputProperties(int i) const {
    checkOutput(i);
    return out_props_[i];
  }

  std::vector<int> inputShape(int i) const {
    checkInput(i);
    return shapeOf(in_props_[i]);
  }
  std::vector<int> outputShape(int i) const {
    checkOutput(i);
    return shapeOf(out_props_[i]);
  }
  int inputType(int i) const {
    checkInput(i);
    return in_props_[i].tensorType;
  }
  int outputType(int i) const {
    checkOutput(i);
    return out_props_[i].tensorType;
  }

  /// Byte size of input[i] in the device layout (post stride-resolution):
  /// stride[0] * dim[0]. The buffer behind it may be larger — some models declare
  /// an aligned size beyond the last element, and the runtime may read up to it.
  std::size_t inputBytes(int i) const {
    checkInput(i);
    return in_bytes_[i];
  }

  /// Byte size of input[i] as a PACKED (contiguous, row-major) host array —
  /// product of the valid dims times the element size. Differs from
  /// inputBytes(i) whenever the model pads a dimension; see setInput().
  std::size_t inputPackedBytes(int i) const;

  /// Resolved byte strides of input[i], innermost last (dynamic -1 strides are
  /// resolved at load time). Anyone writing an input buffer directly instead of
  /// through setInput() must honor these.
  std::vector<std::int64_t> inputStride(int i) const;

  /// Resolved byte strides of output[i], innermost last. Outputs are padded too
  /// — a [1,133,64,48] F32 heatmap comes back with a 256-byte row stride, so a
  /// flat reshape of outputData() shears every map. outputAsFloat() handles this;
  /// anyone reading the buffer directly needs these.
  std::vector<std::int64_t> outputStride(int i) const;

  /// Copy `bytes` of host data into input[i]'s device buffer and flush.
  ///
  /// `bytes` must be either inputPackedBytes(i) — a contiguous row-major array,
  /// which is scattered row by row into the model's (possibly padded) layout —
  /// or inputBytes(i), data already laid out in the device stride. Anything else
  /// throws rather than being copied in as a short prefix: a model whose row
  /// stride is padded (ArcFace R50: 112 f32 = 448 B/row padded to 512) would
  /// silently take a packed array as garbage, shifting every row after the first.
  void setInput(int i, const void* data, std::size_t bytes);

  /// Read-only view of input[i]'s device buffer, in the device layout. For
  /// diagnostics — the way to see how setInput() laid a packed array out.
  const void* inputData(int i) const {
    checkInput(i);
    return input_mem_[i].data();
  }

  /// Zero-copy input: the next infer() reads input[i] where it already is, in
  /// `mem` from `offset` on, instead of from the Engine's own buffer — a decoded
  /// frame, say, or another model's output. Later infer() calls go back to the
  /// Engine's own buffer unless this is called again; so does setInput(i, ...).
  ///
  /// `strides` are byte strides, outermost first (empty: inputStride(i)). The
  /// innermost one must be the element size and the input must fit in `mem`. An
  /// input whose strides the model fixes takes only those; one whose strides are
  /// given at run time (the Y and UV planes of an NV12 model) takes any that are
  /// multiples of 64 bytes, and `mem.phyAddr() + offset` must be a multiple of 64
  /// too. Throws Error otherwise.
  ///
  /// The CPU caches of the bound range are cleaned here, as setInput() cleans the
  /// Engine's buffer. Do not write the memory again before infer() returns. The
  /// Engine keeps the allocation alive until then even if `mem` is destroyed.
  void bindInput(int i, const SysMem& mem, std::uint64_t offset = 0,
                 const std::vector<std::int64_t>& strides = {});

  /// Submit + wait + invalidate output caches. timeout_ms == 0 blocks forever.
  /// On bpurt a non-zero timeout_ms bounds each BPU segment of the model (one with
  /// CPU operators between segments can take longer in all), and 0 means bpurt's
  /// default of 60 s per segment. A run that timed out or failed on the BPU leaves a
  /// bpurt Engine unable to run again: every later infer() throws, so create a new
  /// Engine.
  void infer(int timeout_ms = 0);

  /// Output buffer after infer() (cache already invalidated). Note: this is the
  /// aligned device buffer; honor outputProperties(i).stride for non-contiguous
  /// layouts.
  const void* outputData(int i) const {
    checkOutput(i);
    return output_mem_[i].data();
  }
  std::size_t outputBytes(int i) const {
    checkOutput(i);
    return output_mem_[i].size();
  }

  /// Byte size of output[i] as a PACKED (contiguous, row-major) host array.
  /// The mirror of inputPackedBytes(); differs from outputBytes(i) whenever the
  /// model pads a dimension.
  std::size_t outputPackedBytes(int i) const;

  /// Gather output[i] out of its (possibly padded) device layout into a packed
  /// row-major host array of exactly outputPackedBytes(i) bytes. The dtype is
  /// unchanged — this undoes the padding, not the quantisation (outputAsFloat()
  /// does both).
  ///
  /// Reading the device buffer flat instead is the shear that padding causes:
  /// PointPillars' [1,64,11546,1] head pads each channel by 6 float slots, so a
  /// flat read displaces channel c by 6c and the last channel by 378 pillars —
  /// which looks like a plausible-but-wrong tensor, not like an error.
  void copyOutput(int i, void* dst, std::size_t bytes) const;

  /// Element size in bytes for an hbDNN tensor type (HB_DNN_TENSOR_TYPE_*).
  static std::size_t elemSize(int tensor_type);

 private:
  /// Throw bcdl::Error unless the index names a real input / output. Defined out
  /// of line so this header need not pull in core/status.h.
  void checkInput(int i) const;
  void checkOutput(int i) const;

  static std::vector<int> shapeOf(const hbDNNTensorProperties& p);
  void allocTensors();
  std::vector<std::int64_t> ownStrides(int i) const;
  std::uint64_t requiredBytes(int i, const std::vector<std::int64_t>& strides) const;

  std::string runtime_;
  std::string model_name_;

  std::vector<hbDNNTensorProperties> in_props_;   // input strides resolved
  std::vector<std::size_t> in_bytes_;             // inputBytes()
  std::vector<hbDNNTensorProperties> out_props_;
  std::vector<SysMem> input_mem_;
  std::vector<SysMem> output_mem_;
  std::vector<unsigned char> bound_;      // bindInput() for the next infer()
  std::vector<unsigned char> elsewhere_;  // the runtime still reads input i from a caller's memory

  // Last, so it is released first: the runtime refers to the buffers above.
  std::unique_ptr<detail::EngineBackend> backend_;
};

}  // namespace bcdl
