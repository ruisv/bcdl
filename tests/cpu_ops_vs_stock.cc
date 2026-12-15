// Every kernel in libbcdl_cpu_ops.so against the hobot runtime's own, on the board.
//
//   build/cpu_ops_vs_stock build/libbcdl_cpu_ops.so [--time]
//
// Calls both kernels the way the runtime does — the same argument stack — on the layouts
// the models hand them (padded rows, a padded constant, a 32-byte index tuple) and on the
// ones that must go back to the runtime's kernel (another zero point, per-axis scales, a
// slice scatter, a negative index, other dtypes). Each output must equal the runtime's
// element for element, bit for bit; padding between rows is left as it was by both. Inputs
// are built to tell roundings apart: exact ties, their neighbours, saturation, inf and NaN.
//
// Prints one line per case and exits non-zero on any difference. tests/test_cpu_ops.py
// runs it. --time adds the time of each (min of 3; not under any lock, so indicative).
#include <dlfcn.h>
#include <hobot/dnn/hb_dnn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "hbtl/internal/Dispatch/SliverC.h"
#include "hbtl/internal/Dispatch/Ucp.h"
#include "ude/public/Library.h"
#include "ude/public/Types.h"

using ude::Type;

namespace {

int failures = 0;
bool timing = false;

size_t elemBytes(Type t) {
  switch (t) {
    case Type::bool8: case Type::si8: return 1;
    case Type::si16: case Type::f16: return 2;
    case Type::si32: case Type::f32: return 4;
    default: return 8;
  }
}

// A tensor with explicit byte strides over its own buffer.
struct Tensor {
  Type dt = Type::f32;
  std::vector<int64_t> shape, stride;
  std::vector<uint8_t> buf;

  // `pad[d]`: extra elements after dimension d's extent (the BPU pads rows).
  Tensor(Type t, std::vector<int64_t> s, std::vector<int64_t> pad = {}) : dt(t), shape(std::move(s)) {
    stride.assign(shape.size(), 0);
    int64_t e = int64_t(elemBytes(t));
    for (size_t d = shape.size(); d-- > 0;) {
      stride[d] = e;
      e *= shape[d] + (d < pad.size() ? pad[d] : 0);
    }
    buf.assign(size_t(std::max<int64_t>(e, 1)), 0xA5);
  }
  ude::TensorRef ref() {
    ude::TensorRef r;
    r.init(buf.data(), dt, shape.data(), stride.data(), int64_t(shape.size()), buf.size());
    return r;
  }
  int64_t count() const {
    int64_t n = 1;
    for (int64_t v : shape) n *= v;
    return n;
  }
  // Byte offset of the i-th element in row-major order.
  int64_t offset(int64_t i) const {
    int64_t o = 0;
    for (size_t d = shape.size(); d-- > 0;) {
      o += (i % shape[d]) * stride[d];
      i /= shape[d];
    }
    return o;
  }
  template <typename T> T& at(int64_t i) { return *reinterpret_cast<T*>(buf.data() + offset(i)); }
};

ude::Variable doubles(std::vector<double>& v) {
  ude::VectorRef r;
  r.init(v.data(), v.size() * sizeof(double), Type::f64);
  return ude::Variable(r, Type::F64Vec);
}
ude::Variable int64s(std::vector<int64_t>& v) {
  ude::VectorRef r;
  r.init(v.data(), v.size() * sizeof(int64_t), Type::si64);
  return ude::Variable(r, Type::Int64Vec);
}

const ude::UdeLibrary* ours = nullptr;

const ude::Kernel* find(const ude::UdeLibrary* lib, const char* name, ude::DispatchKey key) {
  if (lib == nullptr) return nullptr;
  for (const auto& k : *lib->getKernels())
    if (k->name && std::strcmp(k->name, name) == 0 && k->key == key) return k.get();
  return nullptr;
}
const ude::Kernel* stock(const char* name) {
  if (const ude::Kernel* k = find(hbtl::getUcpHandle(), name, ude::DispatchKey::UCP)) return k;
  return find(hbtl::getSliverCHandle(), name, ude::DispatchKey::REFERENCE);
}

double msOf(const std::function<void()>& f) {
  double best = 1e30;
  for (int i = 0; i < 3; ++i) {
    const auto t = std::chrono::steady_clock::now();
    f();
    best = std::min(best, std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t).count());
  }
  return best;
}

// Run the op with both kernels on copies of `out` and compare. `args` builds the stack for
// a given output tensor.
void compare(const char* what, const char* op, Tensor& out,
             const std::function<std::vector<ude::Variable>(Tensor&)>& args) {
  const ude::Kernel* mine = find(ours, op, ude::DispatchKey::CUSTOM);
  const ude::Kernel* theirs = stock(op);
  if (!mine || !theirs) {
    std::printf("FAIL %-44s kernel missing (ours %p, stock %p)\n", what, (const void*)mine,
                (const void*)theirs);
    ++failures;
    return;
  }
  Tensor a = out, b = out;
  const auto call = [&](const ude::Kernel* k, Tensor& o) {
    std::vector<ude::Variable> v = args(o);
    std::vector<ude::Variable*> stack;
    for (auto& x : v) stack.push_back(&x);
    const ude::Status s = k->invoke(stack);
    return s.failed() ? std::string(s.getMsg()) : std::string();
  };
  const std::string ea = call(theirs, a), eb = call(mine, b);
  if (!ea.empty() || !eb.empty()) {
    std::printf("FAIL %-44s stock: %s / ours: %s\n", what, ea.empty() ? "ok" : ea.c_str(),
                eb.empty() ? "ok" : eb.c_str());
    ++failures;
    return;
  }
  const size_t eb_ = elemBytes(out.dt);
  int64_t differ = 0, first = -1;
  std::vector<uint8_t> logical(a.buf.size(), 0);
  for (int64_t i = 0; i < out.count(); ++i) {
    const int64_t o = out.offset(i);
    std::fill_n(logical.begin() + o, eb_, 1);
    if (std::memcmp(a.buf.data() + o, b.buf.data() + o, eb_) != 0) {
      if (first < 0) first = i;
      ++differ;
    }
  }
  int64_t padDiffer = 0;
  for (size_t i = 0; i < a.buf.size(); ++i)
    if (!logical[i] && a.buf[i] != b.buf[i]) ++padDiffer;
  std::string t;
  if (timing) {
    char s[96];
    std::snprintf(s, sizeof s, "  stock %8.2f ms  ours %7.2f ms",
                  msOf([&] { call(theirs, a); }), msOf([&] { call(mine, b); }));
    t = s;
  }
  if (differ || padDiffer) {
    ++failures;
    std::printf("FAIL %-44s %lld of %lld elements differ (first %lld), %lld padding bytes\n", what,
                (long long)differ, (long long)out.count(), (long long)first, (long long)padDiffer);
  } else {
    std::printf("ok   %-44s %lld elements identical%s\n", what, (long long)out.count(), t.c_str());
  }
}

std::mt19937 rng(11);

// f32 values that probe a quantizer of `scale`: ties of x * float(1/scale), their
// neighbours, saturation, specials, and plain noise.
void fillForQuantize(Tensor& x, double scale) {
  const float mul = float(1.0 / scale);
  std::normal_distribution<float> noise(0.0f, 12000.0f / mul);
  const int64_t n = x.count();
  for (int64_t i = 0; i < n; ++i) {
    float v;
    switch (i % 8) {
      case 0: case 1: v = (float(int64_t(rng() % 70000) - 35000) + 0.5f) / mul; break;
      case 2: v = std::nextafter((float(int64_t(rng() % 70000) - 35000) + 0.5f) / mul, INFINITY); break;
      case 3: v = std::nextafter((float(int64_t(rng() % 70000) - 35000) + 0.5f) / mul, -INFINITY); break;
      default: v = noise(rng);
    }
    if (i % 9973 == 0) v = INFINITY;
    if (i % 9973 == 1) v = -INFINITY;
    if (i % 9973 == 2) v = NAN;
    if (i % 9973 == 3) v = -0.0f;
    x.at<float>(i) = v;
  }
}

void quantizeCase(const char* what, std::vector<int64_t> shape, std::vector<int64_t> outPad,
                  double scale, int64_t zero = 0, bool narrow = false, Type outType = Type::si16) {
  Tensor in(Type::f32, shape), out(outType, shape, outPad);
  fillForQuantize(in, scale);
  std::vector<double> sc{scale};
  std::vector<int64_t> zp{zero};
  compare(what, "quant::quantize", out, [&](Tensor& o) {
    return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(in.ref()), doubles(sc),
                                      int64s(zp), ude::Variable(false), ude::Variable(int64_t(0)),
                                      ude::Variable(narrow)};
  });
}

void dequantizeCase(const char* what, std::vector<int64_t> shape, std::vector<int64_t> inPad,
                    double scale, int64_t zero = 0) {
  Tensor in(Type::si16, shape, inPad), out(Type::f32, shape);
  for (int64_t i = 0; i < in.count(); ++i) in.at<int16_t>(i) = int16_t(i * 7919 + (i >> 16));
  std::vector<double> sc{scale};
  std::vector<int64_t> zp{zero};
  compare(what, "quant::dequantize", out, [&](Tensor& o) {
    return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(in.ref()), doubles(sc),
                                      int64s(zp), ude::Variable(false), ude::Variable(int64_t(0))};
  });
}

void resizeCase(const char* what, std::vector<int64_t> in_, std::vector<int64_t> out_,
                std::vector<double> off, std::vector<double> step, bool padBorder = true,
                std::vector<int64_t> inPad = {}, std::vector<int64_t> outPad = {}) {
  Tensor in(Type::f32, in_, inPad), out(Type::f32, out_, outPad);
  std::normal_distribution<float> v(0.0f, 1.0f);
  for (int64_t i = 0; i < in.count(); ++i) in.at<float>(i) = v(rng);
  std::vector<double> ratio{0.0, 0.0};
  std::vector<int64_t> sizes{out_[1], out_[2]};
  compare(what, "native::Resize2dBilinearNHWC", out, [&](Tensor& o) {
    return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(in.ref()), doubles(off),
                                      doubles(step), ude::Variable(padBorder), ude::Variable(0.5),
                                      doubles(ratio), int64s(sizes)};
  });
}

// PointPillars VFE: out[i, j, col] = updates[i, j, 0], everything else from data.
void scatterColumnCase(const char* what, int64_t col, bool paddedData, bool inPlace) {
  const int64_t P = 11546, N = 32;
  Tensor data(Type::f32, {P, N, 3}, paddedData ? std::vector<int64_t>{0, 0, 1} : std::vector<int64_t>{});
  Tensor idx(Type::si64, {P, N, 1, 3}, {0, 0, 0, 1});   // tuples 32 bytes apart
  Tensor upd(Type::f32, {P, N, 1}), out(Type::f32, {P, N, 3});
  std::normal_distribution<float> v(0.0f, 3.0f);
  for (int64_t i = 0; i < data.count(); ++i) data.at<float>(i) = v(rng);
  for (int64_t i = 0; i < upd.count(); ++i) upd.at<float>(i) = v(rng);
  for (int64_t t = 0; t < P * N; ++t) {
    idx.at<int64_t>(t * 3) = t / N;
    idx.at<int64_t>(t * 3 + 1) = t % N;
    idx.at<int64_t>(t * 3 + 2) = col;
  }
  if (inPlace) out = data;
  const char* none = "none";
  compare(what, "native::ScatterND", out, [&](Tensor& o) {
    return std::vector<ude::Variable>{ude::Variable(o.ref()),
                                      ude::Variable(inPlace ? o.ref() : data.ref()),
                                      ude::Variable(idx.ref()), ude::Variable(upd.ref()),
                                      ude::Variable(ude::StringRef{none, 4})};
  });
}

// Random tuples into a small tensor: repeats (the last update wins), and optionally a
// negative index or a slice scatter, which go to the runtime's kernel.
void scatterRandomCase(const char* what, bool negative, bool slices, const char* reduction) {
  Tensor data(Type::f32, {7, 5, 3});
  const int64_t k = slices ? 2 : 3, n = 60;
  Tensor idx(Type::si64, {n, k});
  Tensor upd(Type::f32, slices ? std::vector<int64_t>{n, 3} : std::vector<int64_t>{n});
  Tensor out(Type::f32, {7, 5, 3});
  for (int64_t i = 0; i < data.count(); ++i) data.at<float>(i) = float(i);
  for (int64_t i = 0; i < upd.count(); ++i) upd.at<float>(i) = 100.0f + float(i);
  for (int64_t t = 0; t < n; ++t) {
    idx.at<int64_t>(t * k) = int64_t(rng() % 7);
    idx.at<int64_t>(t * k + 1) = int64_t(rng() % 5);
    if (k == 3) idx.at<int64_t>(t * k + 2) = int64_t(rng() % 3);
  }
  if (negative) idx.at<int64_t>(5 * k + 1) = -2;
  compare(what, "native::ScatterND", out, [&](Tensor& o) {
    return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(data.ref()),
                                      ude::Variable(idx.ref()), ude::Variable(upd.ref()),
                                      ude::Variable(ude::StringRef{reduction, std::strlen(reduction)})};
  });
}

void greaterCase(const char* what, std::vector<int64_t> sa, std::vector<int64_t> sb,
                 std::vector<int64_t> so, Type t = Type::si32) {
  Tensor a(t, sa), b(t, sb), out(Type::bool8, so);
  for (int64_t i = 0; i < a.count(); ++i) {
    if (t == Type::si32) a.at<int32_t>(i) = int32_t(rng() % 40) - 4;
    else a.at<float>(i) = float(int32_t(rng() % 40) - 4) * 0.5f;
  }
  for (int64_t i = 0; i < b.count(); ++i) {
    if (t == Type::si32) b.at<int32_t>(i) = int32_t(i % 33);
    else b.at<float>(i) = float(i % 33) * 0.5f;
  }
  compare(what, "native::Greater", out, [&](Tensor& o) {
    return std::vector<ude::Variable>{ude::Variable(o.ref()), ude::Variable(a.ref()),
                                      ude::Variable(b.ref())};
  });
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <libbcdl_cpu_ops.so> [--time]\n", argv[0]);
    return 2;
  }
  timing = argc > 2 && std::strcmp(argv[2], "--time") == 0;
  std::printf("%s\n", hbDNNGetVersion());
  void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    std::printf("FAIL dlopen: %s\n", dlerror());
    return 1;
  }
  using Main = const ude::UdeLibrary* (*)(uint64_t&, uint64_t&);
  const auto main_ = reinterpret_cast<Main>(dlsym(h, "UDE_LIBRARY_MAIN"));
  uint64_t major = 0, minor = 0;
  ours = main_ ? main_(major, minor) : nullptr;
  if (!ours || ours->getKernels()->empty()) {
    std::printf("FAIL the library registered no kernels (unsupported runtime?)\n");
    return 1;
  }

  // quantize: the models' layouts, then the ones that must fall back
  quantizeCase("quantize backbone [1,64,496,432] rows->448", {1, 64, 496, 432}, {0, 0, 0, 16}, 0.0001471);
  quantizeCase("quantize VFE voxels [11546,32,4]", {11546, 32, 4}, {}, 0.002107);
  quantizeCase("quantize VFE [11546,32,3] rows->4", {11546, 32, 3}, {0, 0, 1}, 0.002107);
  quantizeCase("quantize VFE [11546]", {11546}, {}, 0.0009766);
  quantizeCase("quantize VFE coords [11546,4]", {11546, 4}, {}, 0.0141);
  quantizeCase("quantize DAv2 [1,3,518,686] rows->704", {1, 3, 518, 686}, {0, 0, 0, 18}, 7.897e-05);
  quantizeCase("quantize zero point 3 (stock)", {7, 33}, {}, 0.01, 3);
  quantizeCase("quantize narrow range (stock)", {7, 33}, {}, 0.01, 0, true);
  quantizeCase("quantize to s8 (stock)", {7, 33}, {}, 0.01, 0, false, Type::si8);

  dequantizeCase("dequantize backbone [1,384,248,216] rows<-256", {1, 384, 248, 216}, {0, 0, 0, 40}, 4.641e-05);
  dequantizeCase("dequantize VFE [11546,32,1]", {11546, 32, 1}, {}, 6.101e-05);
  dequantizeCase("dequantize VFE [11546,64]", {11546, 64}, {}, 0.0003946);
  dequantizeCase("dequantize DAv2 [1,518,686] rows<-704", {1, 518, 686}, {0, 0, 18}, 0.000548);
  dequantizeCase("dequantize zero point -5 (stock)", {9, 17}, {}, 0.01, -5);

  resizeCase("resize LingBot [240,320,64] x2", {1, 240, 320, 64}, {1, 480, 640, 64}, {-0.25, -0.25}, {0.5, 0.5});
  resizeCase("resize align_corners [48,160,256]->[96,320]", {1, 48, 160, 256}, {1, 96, 320, 256},
             {0.0, 0.0}, {47.0 / 95.0, 159.0 / 319.0});
  resizeCase("resize batch 2, padded, odd steps", {2, 13, 17, 6}, {2, 9, 23, 6}, {0.3, -0.7},
             {1.37, 0.71}, true, {0, 0, 0, 2}, {0, 0, 1, 3});
  resizeCase("resize zero padding (stock)", {1, 13, 17, 6}, {1, 26, 34, 6}, {-0.25, -0.25}, {0.5, 0.5}, false);

  scatterColumnCase("scatterND VFE column 0, padded constant data", 0, true, false);
  scatterColumnCase("scatterND VFE column 1, dense data", 1, false, false);
  scatterColumnCase("scatterND VFE column 2, in place", 2, false, true);
  scatterRandomCase("scatterND repeated indices", false, false, "none");
  scatterRandomCase("scatterND negative index (stock)", true, false, "none");
  scatterRandomCase("scatterND slices (stock)", false, true, "none");
  scatterRandomCase("scatterND reduction add (stock)", false, false, "add");

  greaterCase("greater VFE [11546,1] > [1,32]", {11546, 1}, {1, 32}, {11546, 32});
  greaterCase("greater same shape [37,41]", {37, 41}, {37, 41}, {37, 41});
  greaterCase("greater [5,1,7] > [4,7]", {5, 1, 7}, {4, 7}, {5, 4, 7});
  greaterCase("greater [6,9] > [6,1]", {6, 9}, {6, 1}, {6, 9});
  greaterCase("greater f32 (stock)", {11, 1}, {1, 32}, {11, 32}, Type::f32);

  std::printf("%s\n", failures ? "FAILED" : "all identical");
  return failures != 0;
}
