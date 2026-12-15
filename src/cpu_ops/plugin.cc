// libbcdl_cpu_ops.so — faster CPU kernels for the hobot runtime.
//
// A compiled graph is mostly BPU segments, but the operators the BPU cannot take run on the
// CPU in between, one core, in the runtime's own (libhbtl) kernels. In some of the models
// BCDL runs that is most of the frame:
//
//   LingBot depth refinement   3 bilinear upsamplings (Resize2dBilinearNHWC), 580 ms a frame
//   PointPillars VFE           3 ScatterND, 4 quantize, 5 dequantize, a Greater: 280 ms
//   PointPillars backbone      quantize + dequantize of the BEV canvas: 95 ms
//   Depth Anything V2          quantize + dequantize of the image and the depth: 6 ms
//
// The runtime loads extra kernels from the libraries named in HB_NN_CUSTOM_LIB_PATH and
// prefers them over its own, so this library is that. Every kernel here reproduces the
// runtime's result bit for bit (see kernels.h) for the layouts it accepts, and hands any other
// layout, type or attribute to the stock kernel unchanged.
//
// bcdl::enableCpuOps() (include/bcdl/core/runtime.h) switches it on; nothing links against it.
//
//   BCDL_CPU_OPS_THREADS=n   cores used per operator, the calling thread included
//                            (default: 2, or 4 on a board with 12 cores or more)
#include <hobot/dnn/hb_dnn.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

#include "cpu_ops/kernels.h"
#include "cpu_ops/rows.h"
#include "cpu_ops/runtime_version.h"
#include "cpu_ops/worker_pool.h"
#include "hbtl/internal/Dispatch/SliverC.h"
#include "hbtl/internal/Dispatch/Ucp.h"
#include "ude/public/Library.h"
#include "ude/public/Status.h"
#include "ude/public/Types.h"

namespace {

// ---- argument types ----------------------------------------------------------------------
// The kernels take double[] / int64_t[] / string attributes. ude's own type table has no
// entry for a vector of doubles and gives strings the id of a pointer, so these carry the
// runtime's reference and tell ude which type id they stand for.
struct Doubles {
  ude::VectorRef ref{};
  const double* data() const { return static_cast<const double*>(ref.data); }
  size_t size() const { return ref.size / sizeof(double); }
};
struct Int64s {
  ude::VectorRef ref{};
  const int64_t* data() const { return static_cast<const int64_t*>(ref.data); }
  size_t size() const { return ref.size / sizeof(int64_t); }
};
struct Str {
  ude::StringRef ref{};
  bool is(const char* s) const {
    return ref.data && ref.len == std::strlen(s) && std::memcmp(ref.data, s, ref.len) == 0;
  }
};

}  // namespace

namespace ude {
#define BCDL_REF_CASTER(T, ID, R)                                                    \
  template <>                                                                        \
  class TypeCaster<T> {                                                              \
   public:                                                                           \
    Status load(Variable* v, size_t = 0) {                                           \
      if (v == nullptr || v->getType() != (ID))                                      \
        return Status::failure(true, "bcdl_cpu_ops: unexpected argument type");      \
      value.ref = v->getRef<R>();                                                    \
      return Status::success();                                                      \
    }                                                                                \
    Status sync(Variable*) { return Status::success(); }                             \
    UDE_TYPE_CASTER(T, ID)                                                           \
  };
BCDL_REF_CASTER(Doubles, Type::F64Vec, VectorRef)
BCDL_REF_CASTER(Int64s, Type::Int64Vec, VectorRef)
BCDL_REF_CASTER(Str, Type::str, StringRef)
#undef BCDL_REF_CASTER
}  // namespace ude

namespace {

using bcdl::cpu_ops::Rows;
using ude::Type;

// ---- threads -----------------------------------------------------------------------------
int threadCount() {
  static const int n = [] {
    if (const char* e = std::getenv("BCDL_CPU_OPS_THREADS")) {
      const int v = std::atoi(e);
      if (v >= 1) return v < 16 ? v : 16;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    const int cores = sched_getaffinity(0, sizeof set, &set) == 0 ? CPU_COUNT(&set) : 1;
    return cores < 3 ? 1 : cores < 12 ? 2 : 4;
  }();
  return n;
}

// Below this many bytes moved, handing work to another core costs more than it brings.
constexpr size_t kParallelBytes = 1 << 20;

bcdl::cpu_ops::WorkerPool& pool() {
  static auto* p = new bcdl::cpu_ops::WorkerPool(threadCount());   // lives until exit
  return *p;
}

// fn(begin, end) over [0, n) — rows or elements — split across the pool when the work is
// large enough and the pool is free; on the calling thread otherwise.
template <typename Fn>
void parallelFor(int64_t n, size_t bytes, Fn& fn) {
  if (n <= 0) return;
  const int threads = threadCount();
  if (threads > 1 && n > 1 && bytes >= kParallelBytes) {
    struct Split {
      int64_t n, per;
      Fn* fn;
    };
    const int64_t chunks = std::min<int64_t>(n, threads * 4);
    Split s{n, (n + chunks - 1) / chunks, &fn};
    const auto run = [](void* arg, uint32_t i) {
      const Split& p = *static_cast<const Split*>(arg);
      const int64_t b = int64_t(i) * p.per, e = std::min(p.n, b + p.per);
      if (b < e) (*p.fn)(b, e);
    };
    if (pool().run(run, &s, uint32_t((n + s.per - 1) / s.per))) return;
  }
  fn(int64_t(0), n);
}

// ---- tensors -----------------------------------------------------------------------------
size_t elemBytes(Type t) {
  switch (t) {
    case Type::bool8: case Type::si8: case Type::ui8: return 1;
    case Type::si16: case Type::ui16: case Type::f16: return 2;
    case Type::si32: case Type::ui32: case Type::f32: return 4;
    case Type::si64: case Type::ui64: case Type::f64: return 8;
    default: return 0;
  }
}

// The bytes a tensor's elements cover, [lo, hi); false for negative strides.
struct Extent {
  const char *lo = nullptr, *hi = nullptr;
};
bool extentOf(const ude::TensorRef& t, Extent& e) {
  const size_t eb = elemBytes(t.dtype);
  if (eb == 0 || t.rank < 0) return false;
  int64_t last = 0;
  for (int64_t d = 0; d < t.rank; ++d) {
    if (t.shape[d] <= 0) {   // empty
      e.lo = e.hi = static_cast<const char*>(t.data);
      return t.shape[d] == 0;
    }
    if (t.stride[d] < 0) return false;
    last += (t.shape[d] - 1) * t.stride[d];
  }
  e.lo = static_cast<const char*>(t.data);
  e.hi = e.lo + last + int64_t(eb);
  return true;
}
// True when both are well-formed and share no byte.
bool disjoint(const ude::TensorRef& a, const ude::TensorRef& b) {
  Extent x, y;
  if (!extentOf(a, x) || !extentOf(b, y)) return false;
  return x.lo == x.hi || y.lo == y.hi || x.hi <= y.lo || y.hi <= x.lo;
}
bool sameShape(const ude::TensorRef& a, const ude::TensorRef& b) {
  if (a.rank != b.rank) return false;
  for (int64_t d = 0; d < a.rank; ++d)
    if (a.shape[d] != b.shape[d]) return false;
  return true;
}
bool sameLayout(const ude::TensorRef& a, const ude::TensorRef& b) {
  if (a.data != b.data || a.dtype != b.dtype || !sameShape(a, b)) return false;
  for (int64_t d = 0; d < a.rank; ++d)
    if (a.shape[d] > 1 && a.stride[d] != b.stride[d]) return false;
  return true;
}

// ---- the stock kernels -------------------------------------------------------------------
// The runtime's own kernel for a signature: its UCP kernel where it has one, else its
// reference kernel — the order the runtime itself picks them in when no custom kernel is
// registered. Found in the kernel libraries directly; the runtime does not keep its
// dispatcher where a library can reach it.
const ude::Kernel* stockKernel(const char* name, std::initializer_list<Type> ins) {
  const ude::Kernel* reference = nullptr;
  for (const ude::UdeLibrary* lib : {hbtl::getUcpHandle(), hbtl::getSliverCHandle()}) {
    if (lib == nullptr) continue;
    for (const auto& k : *lib->getKernels()) {
      if (!k->name || std::strcmp(k->name, name) != 0 || k->outs != 1 ||
          k->outTypes[0] != Type::tensor || k->ins != ins.size() ||
          !std::equal(ins.begin(), ins.end(), k->inTypes.begin()))
        continue;
      if (k->key == ude::DispatchKey::UCP) return k.get();
      if (k->key == ude::DispatchKey::REFERENCE) reference = k.get();
    }
  }
  return reference;
}

ude::Status runStock(const ude::Kernel* k, std::initializer_list<ude::Variable> args) {
  if (k == nullptr) return ude::Status::failure(true, "bcdl_cpu_ops: the runtime has no kernel for this");
  std::vector<ude::Variable> vars(args);
  std::vector<ude::Variable*> stack;
  stack.reserve(vars.size());
  for (auto& v : vars) stack.push_back(&v);
  return k->invoke(stack);
}

ude::Variable var(const Doubles& v) { return ude::Variable(v.ref, Type::F64Vec); }
ude::Variable var(const Int64s& v) { return ude::Variable(v.ref, Type::Int64Vec); }
ude::Variable var(const Str& v) { return ude::Variable(v.ref); }

// ---- native::Resize2dBilinearNHWC --------------------------------------------------------
bool coordinatesSane(double offset, double step, int64_t n) {
  const double a = offset, b = offset + step * double(n - 1);
  return std::isfinite(a) && std::isfinite(b) && std::fabs(a) < 1e9 && std::fabs(b) < 1e9;
}

ude::Status resize(ude::TensorRef& out, const ude::TensorRef& in, const Doubles& offset,
                   const Doubles& step, bool padBorder, double padValue, const Doubles& ratio,
                   const Int64s& sizes) {
  // [N, H, W, C] f32, channels contiguous, edge pixels repeated (padBorder).
  const bool handled =
      out.rank == 4 && in.rank == 4 && out.dtype == Type::f32 && in.dtype == Type::f32 &&
      out.shape[0] == in.shape[0] && out.shape[3] == in.shape[3] && in.shape[1] > 0 &&
      in.shape[2] > 0 && out.shape[1] > 0 && out.shape[2] > 0 && out.shape[3] > 0 &&
      out.stride[3] == 4 && in.stride[3] == 4 && padBorder && offset.size() == 2 &&
      step.size() == 2 && coordinatesSane(offset.data()[0], step.data()[0], out.shape[1]) &&
      coordinatesSane(offset.data()[1], step.data()[1], out.shape[2]) && disjoint(out, in);
  if (!handled) {
    static const ude::Kernel* stock = stockKernel(
        "native::Resize2dBilinearNHWC", {Type::tensor, Type::F64Vec, Type::F64Vec, Type::bool8,
                                         Type::f64, Type::F64Vec, Type::Int64Vec});
    return runStock(stock, {ude::Variable(out), ude::Variable(in), var(offset), var(step),
                            ude::Variable(padBorder), ude::Variable(padValue), var(ratio),
                            var(sizes)});
  }
  const int64_t oh = out.shape[1], ow = out.shape[2], c = out.shape[3];
  std::vector<bcdl::cpu_ops::Tap> xs(static_cast<size_t>(ow));
  for (int64_t x = 0; x < ow; ++x)
    xs[size_t(x)] = bcdl::cpu_ops::resizeTap(offset.data()[1], step.data()[1], x, in.shape[2]);
  const double oy = offset.data()[0], sy = step.data()[0];
  const int64_t ih = in.shape[1];
  const char* src = static_cast<const char*>(in.data);
  char* dst = static_cast<char*>(out.data);
  auto rows = [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int64_t n = r / oh, y = r % oh;
      const bcdl::cpu_ops::Tap t = bcdl::cpu_ops::resizeTap(oy, sy, y, ih);
      const char* plane = src + n * in.stride[0];
      bcdl::cpu_ops::resizeRow(plane + t.i0 * in.stride[1], plane + t.i1 * in.stride[1],
                               size_t(in.stride[2]), t.w, xs.data(), size_t(ow), size_t(c),
                               dst + n * out.stride[0] + y * out.stride[1], size_t(out.stride[2]));
    }
  };
  parallelFor(out.shape[0] * oh, size_t(out.shape[0] * oh * ow * c) * 4, rows);
  return ude::Status::success();
}

// ---- native::ScatterND -------------------------------------------------------------------
// out = data; out[indices[i]] = updates[i], one element per index tuple, in order (a
// repeated index keeps the last update, as the runtime's does). Any index outside
// [0, size) goes to the runtime's kernel, which is also the one that knows what to do
// with it.

// 4-byte elements, `n` of them, `so` / `sd` bytes apart.
inline void copy4(char* o, int64_t so, const char* s, int64_t sd, int64_t n) {
  if (so == 4 && sd == 4 && n >= 16) {
    std::memcpy(o, s, size_t(n) * 4);
    return;
  }
  for (int64_t i = 0; i < n; ++i, o += so, s += sd) std::memcpy(o, s, 4);
}

ude::Status scatterND(ude::TensorRef& out, const ude::TensorRef& data,
                      const ude::TensorRef& indices, const ude::TensorRef& updates,
                      const Str& reduction) {
  const int64_t r = data.rank, q = indices.rank;
  bool handled = reduction.is("none") && out.dtype == Type::f32 && data.dtype == Type::f32 &&
                 updates.dtype == Type::f32 && indices.dtype == Type::si64 && r >= 1 &&
                 q >= 1 && indices.shape[q - 1] == r && updates.rank == q - 1 &&
                 sameShape(out, data) && disjoint(out, indices) && disjoint(out, updates) &&
                 (sameLayout(out, data) || disjoint(out, data));
  for (int64_t d = 0; handled && d < q - 1; ++d) handled = updates.shape[d] == indices.shape[d];
  Rows<2> tuples;   // index tuples and updates, in the same order
  if (handled) {
    const int64_t* st[2] = {indices.stride, updates.stride};
    handled = tuples.init(q - 1, indices.shape, st);
  }
  // First pass: the byte offset in `out` of every update, each index checked before
  // anything is written. Also whether the offsets only ever increase — then no two updates
  // land on one element and the second pass can be split across threads too.
  static thread_local std::vector<int64_t> offsets;
  const int64_t total = handled ? tuples.rows() * tuples.inner() : 0;
  const char* ix = static_cast<const char*>(indices.data);
  const int64_t comp = indices.stride[q - 1];
  const auto target = [&](const char* tuple) -> int64_t {   // -1: out of range
    int64_t o = 0;
    for (int64_t d = 0; d < r; ++d) {
      const int64_t v = *reinterpret_cast<const int64_t*>(tuple + d * comp);
      if (v < 0 || v >= out.shape[d]) return -1;
      o += v * out.stride[d];
    }
    return o;
  };
  std::atomic<bool> outOfRange{false}, unordered{false};
  if (handled) {
    offsets.resize(size_t(total));
    int64_t* offs = offsets.data();
    auto pass = [&](int64_t begin, int64_t end) {
      int64_t prev = -1;
      if (begin > 0) {
        int64_t o[2];
        tuples.elementOffsets(begin - 1, o);
        prev = target(ix + o[0]);
      }
      bool ordered = true;
      int64_t k = begin;
      tuples.eachSpan(begin, end, [&](const int64_t* off, int64_t n) {
        const char* p = ix + off[0];
        for (int64_t i = 0; i < n; ++i, ++k, p += tuples.innerStride(0)) {
          const int64_t o = target(p);
          if (o < 0) outOfRange.store(true, std::memory_order_relaxed);
          ordered = ordered && o > prev;
          prev = o;
          offs[k] = o;
        }
      });
      if (!ordered) unordered.store(true, std::memory_order_relaxed);
    };
    parallelFor(total, size_t(total) * size_t(r) * 8, pass);
    handled = !outOfRange.load();
  }
  if (!handled) {
    static const ude::Kernel* stock = stockKernel(
        "native::ScatterND", {Type::tensor, Type::tensor, Type::tensor, Type::str});
    return runStock(stock, {ude::Variable(out), ude::Variable(data), ude::Variable(indices),
                            ude::Variable(updates), var(reduction)});
  }
  char* dst = static_cast<char*>(out.data);
  if (!sameLayout(out, data)) {
    Rows<2> copy;
    const int64_t* st[2] = {out.stride, data.stride};
    if (!copy.init(r, out.shape, st)) return ude::Status::failure(true, "bcdl_cpu_ops: rank");
    const char* src = static_cast<const char*>(data.data);
    const int64_t n = copy.rows() * copy.inner();
    auto body = [&](int64_t begin, int64_t end) {
      copy.eachSpan(begin, end, [&](const int64_t* off, int64_t m) {
        copy4(dst + off[0], copy.innerStride(0), src + off[1], copy.innerStride(1), m);
      });
    };
    parallelFor(n, size_t(n) * 8, body);
  }
  const char* upd = static_cast<const char*>(updates.data);
  const int64_t* offs = offsets.data();
  auto second = [&](int64_t begin, int64_t end) {
    int64_t k = begin;
    tuples.eachSpan(begin, end, [&](const int64_t* off, int64_t n) {
      const char* u = upd + off[1];
      for (int64_t i = 0; i < n; ++i, ++k, u += tuples.innerStride(1))
        std::memcpy(dst + offs[k], u, 4);
    });
  };
  if (unordered.load()) second(0, total);   // in order: the last of repeated updates wins
  else parallelFor(total, size_t(total) * 16, second);
  return ude::Status::success();
}

// ---- quant::quantize / quant::dequantize -------------------------------------------------
// One scale for the whole tensor, zero point 0, f32 <-> s16, rows contiguous (padding
// between rows is fine: the BPU pads them).
bool perTensor(const Doubles& scales, const Int64s& zeros, bool hasAxis) {
  return !hasAxis && scales.size() == 1 && zeros.size() == 1 && zeros.data()[0] == 0 &&
         std::isfinite(scales.data()[0]) && scales.data()[0] > 0;
}

// Rows of `out` and `in` with contiguous elements, or false.
bool contiguousRows(const ude::TensorRef& out, const ude::TensorRef& in, Rows<2>& rows) {
  const int64_t* st[2] = {out.stride, in.stride};
  return sameShape(out, in) && disjoint(out, in) && rows.init(out.rank, out.shape, st) &&
         (rows.inner() == 1 || (rows.innerStride(0) == int64_t(elemBytes(out.dtype)) &&
                                rows.innerStride(1) == int64_t(elemBytes(in.dtype))));
}

ude::Status quantize(ude::TensorRef& out, const ude::TensorRef& in, const Doubles& scales,
                     const Int64s& zeros, bool hasAxis, int64_t axis, bool narrowRange) {
  Rows<2> rows;
  if (!(out.dtype == Type::si16 && in.dtype == Type::f32 && !narrowRange &&
        perTensor(scales, zeros, hasAxis) && contiguousRows(out, in, rows))) {
    static const ude::Kernel* stock = stockKernel(
        "quant::quantize", {Type::tensor, Type::F64Vec, Type::Int64Vec, Type::bool8, Type::si64,
                            Type::bool8});
    return runStock(stock, {ude::Variable(out), ude::Variable(in), var(scales), var(zeros),
                            ude::Variable(hasAxis), ude::Variable(axis),
                            ude::Variable(narrowRange)});
  }
  const float mul = bcdl::cpu_ops::quantizeMultiplier(scales.data()[0]);
  char* dst = static_cast<char*>(out.data);
  const char* src = static_cast<const char*>(in.data);
  const int64_t n = rows.rows() * rows.inner();
  auto body = [&](int64_t begin, int64_t end) {
    rows.eachSpan(begin, end, [&](const int64_t* off, int64_t m) {
      bcdl::cpu_ops::quantizeRow(reinterpret_cast<const float*>(src + off[1]),
                                 reinterpret_cast<int16_t*>(dst + off[0]), size_t(m), mul);
    });
  };
  parallelFor(n, size_t(n) * 6, body);
  return ude::Status::success();
}

ude::Status dequantize(ude::TensorRef& out, const ude::TensorRef& in, const Doubles& scales,
                       const Int64s& zeros, bool hasAxis, int64_t axis) {
  Rows<2> rows;
  if (!(out.dtype == Type::f32 && in.dtype == Type::si16 && perTensor(scales, zeros, hasAxis) &&
        contiguousRows(out, in, rows))) {
    static const ude::Kernel* stock = stockKernel(
        "quant::dequantize", {Type::tensor, Type::F64Vec, Type::Int64Vec, Type::bool8, Type::si64});
    return runStock(stock, {ude::Variable(out), ude::Variable(in), var(scales), var(zeros),
                            ude::Variable(hasAxis), ude::Variable(axis)});
  }
  const float scale = static_cast<float>(scales.data()[0]);
  char* dst = static_cast<char*>(out.data);
  const char* src = static_cast<const char*>(in.data);
  const int64_t n = rows.rows() * rows.inner();
  auto body = [&](int64_t begin, int64_t end) {
    rows.eachSpan(begin, end, [&](const int64_t* off, int64_t m) {
      bcdl::cpu_ops::dequantizeRow(reinterpret_cast<const int16_t*>(src + off[1]),
                                   reinterpret_cast<float*>(dst + off[0]), size_t(m), scale);
    });
  };
  parallelFor(n, size_t(n) * 6, body);
  return ude::Status::success();
}

// ---- native::Greater ---------------------------------------------------------------------
// si32 > si32 -> bool, numpy broadcasting (an operand's size-1 dimension repeats).
ude::Status greater(ude::TensorRef& out, const ude::TensorRef& a, const ude::TensorRef& b) {
  constexpr int kMax = Rows<3>::kMaxRank;
  bool handled = out.dtype == Type::bool8 && a.dtype == Type::si32 && b.dtype == Type::si32 &&
                 out.rank <= kMax && a.rank <= out.rank && b.rank <= out.rank &&
                 disjoint(out, a) && disjoint(out, b);
  int64_t sa[kMax] = {}, sb[kMax] = {};
  for (int64_t d = 0; handled && d < out.rank; ++d) {
    // right-aligned: operand dimension d - (out.rank - rank), absent ones broadcast
    const int64_t da = d - (out.rank - a.rank), db = d - (out.rank - b.rank);
    const int64_t na = da >= 0 ? a.shape[da] : 1, nb = db >= 0 ? b.shape[db] : 1;
    handled = (na == out.shape[d] || na == 1) && (nb == out.shape[d] || nb == 1);
    sa[d] = na == out.shape[d] && da >= 0 ? a.stride[da] : 0;
    sb[d] = nb == out.shape[d] && db >= 0 ? b.stride[db] : 0;
  }
  Rows<3> rows;
  if (handled) {
    const int64_t* st[3] = {out.stride, sa, sb};
    handled = rows.init(out.rank, out.shape, st) &&
              (rows.inner() == 1 || rows.innerStride(0) == 1) && rows.innerStride(1) % 4 == 0 &&
              rows.innerStride(2) % 4 == 0;
  }
  if (!handled) {
    static const ude::Kernel* stock = stockKernel("native::Greater", {Type::tensor, Type::tensor});
    return runStock(stock, {ude::Variable(out), ude::Variable(a), ude::Variable(b)});
  }
  char* o = static_cast<char*>(out.data);
  const char *pa = static_cast<const char*>(a.data), *pb = static_cast<const char*>(b.data);
  const int64_t n = rows.rows() * rows.inner();
  const ptrdiff_t ea = rows.innerStride(1) / 4, eb = rows.innerStride(2) / 4;
  auto body = [&](int64_t begin, int64_t end) {
    rows.eachSpan(begin, end, [&](const int64_t* off, int64_t m) {
      bcdl::cpu_ops::greaterRow(reinterpret_cast<const int32_t*>(pa + off[1]), ea,
                                reinterpret_cast<const int32_t*>(pb + off[2]), eb,
                                reinterpret_cast<uint8_t*>(o + off[0]), size_t(m));
    });
  };
  parallelFor(n, size_t(n) * 9, body);
  return ude::Status::success();
}

}  // namespace

UDE_LIBRARY(bcdl_cpu_ops, CUSTOM) {
  // The kernel interface is the runtime's own and has changed between releases: on one
  // it was not built for, this library registers nothing and the stock kernels stay. The
  // check is here and not only in enableCpuOps() because the variable is inherited by child
  // processes, which may run on another copy of the runtime.
  if (!bcdl::cpu_ops::runtimeSupported(hbDNNGetVersion())) return;
  m.def<1>("native::Resize2dBilinearNHWC", resize);
  m.def<1>("native::ScatterND", scatterND);
  m.def<1>("quant::quantize", quantize);
  m.def<1>("quant::dequantize", dequantize);
  m.def<1>("native::Greater", greater);
}
