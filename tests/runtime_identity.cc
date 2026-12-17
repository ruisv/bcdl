// One model through bcdl::Engine on whichever runtime BCDL_RUNTIME selects, for
// tests/test_runtime_identity_board_py.py: run it twice under each runtime and the
// files this writes must be byte-identical.
//
//   runtime_identity <model.hbm> <out-prefix> [--model NAME] [--runs N] [--layouts]
//                    [--time N]
//
// Writes
//   <out-prefix>.meta      every tensor as the Engine describes it (names, shapes, dtypes,
//                          strides, sizes, quantisation), one line each
//   <out-prefix>.out       every output after one inference on fixed pseudo-random
//                          inputs: the valid elements only, gathered through the output
//                          strides (padding bytes are not part of the result — the BPU
//                          leaves whatever was there)
//   <out-prefix>.L<k>.out  with --layouts, for a two-plane NV12 model: the same
//                          inference with the planes bound in place (Engine::bindInput)
//                          at padded row strides, in separate buffers and in one
// and prints "runtime <name>", then "ok" once every check passed:
//   * --runs N (default 2) inferences give the same outputs;
//   * every --layouts run gives the outputs of the copied-in run.
// --time N times N back-to-back infer() calls after one warm-up and prints
// "time_ms min <x> median <y>".
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bcdl/backend/engine.h"
#include "bcdl/core/status.h"
#include "bcdl/core/sys_mem.h"

namespace {

using Bytes = std::vector<uint8_t>;

[[noreturn]] void fail(const std::string& why) {
  std::fprintf(stderr, "FAIL %s\n", why.c_str());
  std::exit(1);
}

// xorshift64*: the same sequence on every run and every runtime.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint64_t next() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1Dull;
  }
  double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

const char* dtypeName(int t) {
  switch (t) {
    case HB_DNN_TENSOR_TYPE_S8: return "s8";
    case HB_DNN_TENSOR_TYPE_U8: return "u8";
    case HB_DNN_TENSOR_TYPE_S16: return "s16";
    case HB_DNN_TENSOR_TYPE_U16: return "u16";
    case HB_DNN_TENSOR_TYPE_F16: return "f16";
    case HB_DNN_TENSOR_TYPE_S32: return "s32";
    case HB_DNN_TENSOR_TYPE_U32: return "u32";
    case HB_DNN_TENSOR_TYPE_F32: return "f32";
    case HB_DNN_TENSOR_TYPE_S64: return "s64";
    case HB_DNN_TENSOR_TYPE_U64: return "u64";
    case HB_DNN_TENSOR_TYPE_F64: return "f64";
    case HB_DNN_TENSOR_TYPE_BOOL8: return "bool";
    default: return "other";
  }
}

std::string vec(const std::vector<int64_t>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
  return s + "]";
}
std::string vec(const std::vector<int>& v) {
  return vec(std::vector<int64_t>(v.begin(), v.end()));
}

std::string describe(const char* kind, int i, const std::string& name,
                     const hbDNNTensorProperties& p, const std::vector<int>& shape,
                     const std::vector<int64_t>& strides) {
  char buf[256];
  std::snprintf(buf, sizeof buf, "%s %d %s %s shape=%s strides=%s aligned=%" PRId64
                " quant=%d axis=%d scales=%d zps=%d",
                kind, i, name.c_str(), dtypeName(p.tensorType), vec(shape).c_str(),
                vec(strides).c_str(), static_cast<int64_t>(p.alignedByteSize),
                static_cast<int>(p.quantiType), p.quantizeAxis, p.scale.scaleLen,
                p.scale.zeroPointLen);
  std::string s = buf;
  for (int k = 0; k < p.scale.scaleLen && p.scale.scaleData; ++k) {
    std::snprintf(buf, sizeof buf, " %a", static_cast<double>(p.scale.scaleData[k]));
    s += buf;
  }
  for (int k = 0; k < p.scale.zeroPointLen && p.scale.zeroPointData; ++k)
    s += " z" + std::to_string(p.scale.zeroPointData[k]);
  return s;
}

template <class T>
void put(Bytes& b, size_t i, T v) {
  std::memcpy(b.data() + i * sizeof(T), &v, sizeof(T));
}

// A packed input of the model's dtype. Inputs some models read as indices or counts get
// values in range: random ones would make the vendor's kernels read out of bounds.
Bytes makeInput(const bcdl::Engine& e, int i) {
  const int t = e.inputType(i);
  const std::string name = e.inputName(i);
  const size_t es = bcdl::Engine::elemSize(t);
  Bytes b(e.inputPackedBytes(i));
  const size_t n = es ? b.size() / es : 0;
  Rng r(1000 + i);
  const std::vector<int> shape = e.inputShape(i);
  for (size_t k = 0; k < n; ++k) {
    switch (t) {
      case HB_DNN_TENSOR_TYPE_F32: {
        float v = static_cast<float>(r.uniform() * 2.0 - 1.0);
        if (name == "voxel_coords") {
          // [N,4] (batch, z, y, x): every pillar its own cell of the 432 x 496 grid.
          const size_t pillar = k / 4, c = k % 4;
          v = c == 2 ? static_cast<float>(pillar / 432) : c == 3 ? static_cast<float>(pillar % 432) : 0.f;
        } else if (name == "voxel_num_points") {
          v = static_cast<float>(1 + r.next() % 32);
        }
        put<float>(b, k, v);
        break;
      }
      case HB_DNN_TENSOR_TYPE_U8: b[k] = static_cast<uint8_t>(r.next() >> 56); break;
      case HB_DNN_TENSOR_TYPE_S8: b[k] = static_cast<uint8_t>(static_cast<int8_t>(r.next() % 101) - 50); break;
      case HB_DNN_TENSOR_TYPE_S16: put<int16_t>(b, k, static_cast<int16_t>(r.next() % 20001) - 10000); break;
      case HB_DNN_TENSOR_TYPE_U16: put<uint16_t>(b, k, static_cast<uint16_t>(r.next() % 20000)); break;
      case HB_DNN_TENSOR_TYPE_S32: put<int32_t>(b, k, name == "token_num" ? 20 : static_cast<int32_t>(r.next() % 100)); break;
      case HB_DNN_TENSOR_TYPE_U32: put<uint32_t>(b, k, static_cast<uint32_t>(r.next() % 100)); break;
      case HB_DNN_TENSOR_TYPE_S64: put<int64_t>(b, k, static_cast<int64_t>(r.next() % 100)); break;
      case HB_DNN_TENSOR_TYPE_F16: put<uint16_t>(b, k, static_cast<uint16_t>(0x3800 + r.next() % 0x400)); break;
      default: b[k * es] = static_cast<uint8_t>(r.next());
    }
  }
  return b;
}

// The valid elements of output i, walking its strides.
void gather(const uint8_t* base, const std::vector<int>& shape, const std::vector<int64_t>& st,
            size_t es, int d, Bytes& out) {
  if (d == static_cast<int>(shape.size())) {
    out.insert(out.end(), base, base + es);
    return;
  }
  for (int k = 0; k < shape[d]; ++k) gather(base + st[d] * k, shape, st, es, d + 1, out);
}

std::vector<Bytes> outputs(const bcdl::Engine& e) {
  std::vector<Bytes> o;
  for (int i = 0; i < e.numOutputs(); ++i) {
    Bytes b;
    const std::vector<int> shape = e.outputShape(i);
    size_t n = 1;
    for (int s : shape) n *= static_cast<size_t>(s);
    const size_t es = bcdl::Engine::elemSize(e.outputType(i));
    b.reserve(n * es);
    gather(static_cast<const uint8_t*>(e.outputData(i)), shape, e.outputStride(i), es, 0, b);
    o.push_back(std::move(b));
  }
  return o;
}

void write(const std::string& path, const std::vector<Bytes>& o) {
  std::ofstream f(path, std::ios::binary);
  for (const auto& b : o) {
    const uint64_t n = b.size();
    f.write(reinterpret_cast<const char*>(&n), sizeof n);
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(n));
  }
  if (!f) fail("cannot write " + path);
}

std::string firstDiff(const std::vector<Bytes>& a, const std::vector<Bytes>& b) {
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] == b[i]) continue;
    size_t k = 0, n = 0;
    for (size_t j = 0; j < std::min(a[i].size(), b[i].size()); ++j)
      if (a[i][j] != b[i][j]) {
        if (!n) k = j;
        ++n;
      }
    return "output " + std::to_string(i) + ": " + std::to_string(n) + " bytes differ, first at " +
           std::to_string(k);
  }
  return "";
}

int64_t alignUp(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

// Copy a packed plane (rows of `row` bytes) into memory at `dst` with row stride `pitch`.
void placePlane(uint8_t* dst, const Bytes& plane, int rows, int64_t row, int64_t pitch) {
  for (int y = 0; y < rows; ++y)
    std::memcpy(dst + y * pitch, plane.data() + y * row, static_cast<size_t>(row));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <model.hbm> <out-prefix> [--model NAME] [--runs N] "
                 "[--layouts] [--time N]\n", argv[0]);
    return 2;
  }
  const std::string path = argv[1], prefix = argv[2];
  std::string model;
  int runs = 2, time_n = 0;
  bool layouts = false;
  for (int a = 3; a < argc; ++a) {
    const std::string s = argv[a];
    if (s == "--model" && a + 1 < argc) model = argv[++a];
    else if (s == "--runs" && a + 1 < argc) runs = std::atoi(argv[++a]);
    else if (s == "--time" && a + 1 < argc) time_n = std::atoi(argv[++a]);
    else if (s == "--layouts") layouts = true;
    else fail("unknown argument " + s);
  }
  try {
    bcdl::Engine e(path, model);
    std::printf("runtime %s\nmodel %s\n", e.runtime().c_str(), e.modelName().c_str());

    std::ofstream meta(prefix + ".meta");
    meta << "model " << e.modelName() << "\n";
    for (int i = 0; i < e.numInputs(); ++i)
      meta << describe("in", i, e.inputName(i), e.inputProperties(i), e.inputShape(i),
                       e.inputStride(i))
           << " bytes=" << e.inputBytes(i) << " packed=" << e.inputPackedBytes(i) << "\n";
    for (int i = 0; i < e.numOutputs(); ++i)
      meta << describe("out", i, e.outputName(i), e.outputProperties(i), e.outputShape(i),
                       e.outputStride(i))
           << " bytes=" << e.outputBytes(i) << " packed=" << e.outputPackedBytes(i) << "\n";
    meta.close();

    std::vector<Bytes> in;
    for (int i = 0; i < e.numInputs(); ++i) in.push_back(makeInput(e, i));
    auto feed = [&] {
      for (int i = 0; i < e.numInputs(); ++i) e.setInput(i, in[i].data(), in[i].size());
    };

    feed();
    e.infer();
    const std::vector<Bytes> ref = outputs(e);
    write(prefix + ".out", ref);
    for (int r = 1; r < runs; ++r) {
      feed();
      e.infer();
      const std::string d = firstDiff(ref, outputs(e));
      if (!d.empty()) fail("run " + std::to_string(r) + " differs from run 0: " + d);
    }

    // The two planes of an NV12 model, bound in place at padded strides.
    const bool nv12 = e.numInputs() == 2 && e.inputType(0) == HB_DNN_TENSOR_TYPE_U8 &&
                      e.inputType(1) == HB_DNN_TENSOR_TYPE_U8 && e.inputShape(0).size() == 4 &&
                      e.inputShape(0)[3] == 1 && e.inputShape(1).size() == 4 &&
                      e.inputShape(1)[3] == 2;
    if (layouts && nv12) {
      const int h = e.inputShape(0)[1], w = e.inputShape(0)[2];
      const int64_t row = w;   // bytes in a row of either plane
      const int64_t tight = alignUp(row, 64);
      struct Layout {
        int64_t pitch, uv_pitch;
        bool one_buffer;
        int64_t gap;   // bytes between the planes in one buffer
      };
      const std::vector<Layout> ls = {
          {tight, tight, false, 0},
          {tight + 64, tight + 128, false, 0},
          {std::max<int64_t>(4096, tight), tight + 64, false, 0},
          {tight + 128, tight + 128, true, 0},
          {tight + 64, tight + 192, true, 4096 + 64},
      };
      for (size_t k = 0; k < ls.size(); ++k) {
        const Layout& L = ls[k];
        const int64_t ybytes = L.pitch * h, uvbytes = L.uv_pitch * (h / 2);
        std::unique_ptr<bcdl::SysMem> one, ym, uvm;
        uint64_t uv_off = 0;
        if (L.one_buffer) {
          uv_off = static_cast<uint64_t>(ybytes + L.gap);
          one = std::make_unique<bcdl::SysMem>(uv_off + uvbytes);
          std::memset(one->data(), 0xA5, one->size());
        } else {
          ym = std::make_unique<bcdl::SysMem>(ybytes);
          uvm = std::make_unique<bcdl::SysMem>(uvbytes);
          std::memset(ym->data(), 0x5A, ym->size());
          std::memset(uvm->data(), 0x3C, uvm->size());
        }
        bcdl::SysMem& Y = one ? *one : *ym;
        bcdl::SysMem& UV = one ? *one : *uvm;
        placePlane(static_cast<uint8_t*>(Y.data()), in[0], h, row, L.pitch);
        placePlane(static_cast<uint8_t*>(UV.data()) + uv_off, in[1], h / 2, row, L.uv_pitch);
        e.bindInput(0, Y, 0, {ybytes, L.pitch, 1, 1});
        e.bindInput(1, UV, uv_off, {uvbytes, L.uv_pitch, 2, 1});
        e.infer();
        const std::vector<Bytes> got = outputs(e);
        write(prefix + ".L" + std::to_string(k) + ".out", got);
        const std::string d = firstDiff(ref, got);
        if (!d.empty())
          fail("layout " + std::to_string(k) + " (pitch " + std::to_string(L.pitch) + "/" +
               std::to_string(L.uv_pitch) + (L.one_buffer ? ", one buffer" : "") +
               ") differs from the copied-in run: " + d);
        // Back on the Engine's own buffers (still holding the copied-in input).
        e.infer();
        const std::string d2 = firstDiff(ref, outputs(e));
        if (!d2.empty()) fail("after layout " + std::to_string(k) + ", own buffers: " + d2);
      }
      std::printf("layouts %zu\n", ls.size());
    }

    if (time_n > 0) {
      feed();
      e.infer();
      std::vector<double> t;
      for (int r = 0; r < time_n; ++r) {
        const auto a = std::chrono::steady_clock::now();
        e.infer();
        t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
      }
      std::sort(t.begin(), t.end());
      std::printf("time_ms min %.3f median %.3f\n", t.front(), t[t.size() / 2]);
    }
    std::printf("ok\n");
  } catch (const std::exception& ex) {
    fail(ex.what());
  }
  return 0;
}
