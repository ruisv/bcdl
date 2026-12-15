// The arithmetic and the threading under libbcdl_cpu_ops.so, without the hobot SDK (any
// aarch64 host; the kernels are NEON):
//
//   c++ -O2 -std=c++17 -ffp-contract=off -pthread -I src tests/test_cpu_ops.cc -o /tmp/t && /tmp/t
//   c++ -O1 -g -fsanitize=thread -std=c++17 -ffp-contract=off -pthread -I src \
//       tests/test_cpu_ops.cc -o /tmp/t && /tmp/t
//
// The kernels must match the runtime's bit for bit, so each one is checked here against a
// plain scalar statement of the runtime's formula (kernels.h says where the formulas come
// from; tests/test_cpu_ops.py checks them against the runtime itself on the board). The
// vector paths, the tails and the strides are where they could part.
//
// The pool is the part that can go wrong quietly: a worker that wakes up late must not
// claim an index of a round that is over, or of the next one with the old arguments. So
// the rounds here change their size and their buffers every time and count every index.
#include "cpu_ops/kernels.h"
#include "cpu_ops/rows.h"
#include "cpu_ops/runtime_version.h"
#include "cpu_ops/worker_pool.h"

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

static int failures = 0;
#define CHECK(cond, ...)                                        \
  do {                                                          \
    if (!(cond)) {                                              \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);          \
      std::printf(__VA_ARGS__);                                 \
      std::printf("\n");                                        \
      ++failures;                                               \
    }                                                           \
  } while (0)

namespace ops = bcdl::cpu_ops;

static bool sameBits(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

// ---- quantize: saturate(round_half_even(x * mul)), NaN -> 0 ------------------------------
static int16_t quantizeRef(float x, float mul) {
  const float p = x * mul;
  if (std::isnan(p)) return 0;
  const float r = std::nearbyint(p);   // the default rounding mode: to nearest, ties to even
  return static_cast<int16_t>(r < -32768.0f ? -32768.0f : r > 32767.0f ? 32767.0f : r);
}

static void testQuantize() {
  std::mt19937 rng(1);
  long checked = 0;
  for (double scale : {0.0001471, 0.002107, 0.0009766, 0.0141, 7.897e-05, 0.5, 1.0, 1e-9, 3e4}) {
    const float mul = ops::quantizeMultiplier(scale);
    std::vector<float> x;
    for (int k = -33000; k <= 33000; k += 3) {
      float t = (static_cast<float>(k) + 0.5f) / mul;   // ties and their neighbours
      for (int j = 0; j < 3; ++j) {
        x.push_back(t);
        x.push_back(-t);
        t = std::nextafter(t, INFINITY);
      }
    }
    std::uniform_real_distribution<float> u(-40000.0f / mul, 40000.0f / mul);
    for (int i = 0; i < 20000; ++i) x.push_back(u(rng));
    for (float s : {0.0f, -0.0f, INFINITY, -INFINITY, NAN, -NAN, FLT_MAX, -FLT_MAX, FLT_MIN,
                    1e-45f, -1e-45f})
      x.push_back(s);
    // every tail length, at every offset of a 16-wide block
    for (size_t start = 0; start < 16; ++start) {
      for (size_t n : {size_t(0), size_t(1), size_t(3), size_t(4), size_t(7), size_t(15),
                       size_t(16), size_t(17), x.size() - start}) {
        std::vector<int16_t> y(n + 2, 0x5555);
        ops::quantizeRow(x.data() + start, y.data() + 1, n, mul);
        for (size_t i = 0; i < n; ++i) {
          const int16_t want = quantizeRef(x[start + i], mul);
          CHECK(y[i + 1] == want, "quantize scale %g x=%.9g: %d, want %d", scale,
                double(x[start + i]), y[i + 1], want);
          ++checked;
          if (failures > 20) return;
        }
        CHECK(y[0] == 0x5555 && y[n + 1] == 0x5555, "quantize wrote outside the row");
      }
    }
  }
  std::printf("quantize: %ld values\n", checked);
}

static void testDequantize() {
  std::vector<int16_t> x(65536 + 9);
  for (int i = 0; i < 65536; ++i) x[size_t(i)] = static_cast<int16_t>(i - 32768);
  for (double scale : {0.0001471, 0.002107, 6.101e-05, 4.641e-05, 0.000548, 1.0, 3.0}) {
    const float s = static_cast<float>(scale);
    for (size_t start : {size_t(0), size_t(1), size_t(5)}) {
      const size_t n = 65536 - start;
      std::vector<float> y(n + 2, -7.0f);
      ops::dequantizeRow(x.data() + start, y.data() + 1, n, s);
      for (size_t i = 0; i < n; ++i)
        CHECK(sameBits(y[i + 1], static_cast<float>(x[start + i]) * s), "dequantize %d * %g",
              x[start + i], scale);
      CHECK(y[0] == -7.0f && y[n + 1] == -7.0f, "dequantize wrote outside the row");
      if (failures > 20) return;
    }
  }
}

// ---- resize ------------------------------------------------------------------------------
static float resizeRef(const std::vector<float>& in, int ih, int iw, int c, int pix, double oy,
                       double sy, double ox, double sx, int y, int x, int k) {
  const auto tap = [](double off, double step, int o, int n, int& i0, int& i1) {
    const double f = off + step * o;
    const double lo = std::floor(f);
    i0 = int(lo) < 0 ? 0 : int(lo) >= n ? n - 1 : int(lo);
    i1 = int(lo) + 1 < 0 ? 0 : int(lo) + 1 >= n ? n - 1 : int(lo) + 1;
    return float(f - lo);
  };
  int y0, y1, x0, x1;
  const float wy = tap(oy, sy, y, ih, y0, y1), wx = tap(ox, sx, x, iw, x0, x1);
  const auto at = [&](int yy, int xx) { return in[size_t((yy * iw + xx) * pix + k)]; };
  (void)c;
  const float a = at(y0, x0), b = at(y0, x1), cc = at(y1, x0), d = at(y1, x1);
  const float top = a + (b - a) * wx, bot = cc + (d - cc) * wx;
  return top + (bot - top) * wy;
}

static void testResize() {
  std::mt19937 rng(3);
  std::normal_distribution<float> val(0.0f, 1.0f);
  struct Case { int ih, iw, oh, ow, c; double oy, sy, ox, sx; } cases[] = {
      {24, 32, 48, 64, 64, -0.25, 0.5, -0.25, 0.5},           // half-pixel 2x (LingBot)
      {12, 40, 48, 160, 7, 0.0, 11.0 / 47, 0.0, 39.0 / 159},  // align_corners
      {10, 10, 7, 13, 5, 0.3, 1.37, -0.1, 0.71},              // downscale, odd steps
      {1, 1, 3, 4, 4, -0.25, 0.5, -0.25, 0.5},                // one pixel
      {5, 6, 9, 11, 1, -3.0, 2.0, 2.5, -0.4},                 // far outside, both edges
      {8, 9, 8, 9, 13, 0.0, 1.0, 0.0, 1.0},                   // identity
  };
  for (const Case& cs : cases) {
    const int pin = cs.c + 3, pout = cs.c + 1;   // pixels padded on both sides
    std::vector<float> in(size_t(cs.ih * cs.iw * pin));
    for (auto& v : in) v = val(rng);
    std::vector<float> out(size_t(cs.oh * cs.ow * pout), 1234.5f);
    std::vector<ops::Tap> xs(size_t(cs.ow));
    for (int x = 0; x < cs.ow; ++x) xs[size_t(x)] = ops::resizeTap(cs.ox, cs.sx, x, cs.iw);
    for (int y = 0; y < cs.oh; ++y) {
      const ops::Tap t = ops::resizeTap(cs.oy, cs.sy, y, cs.ih);
      const char* base = reinterpret_cast<const char*>(in.data());
      const size_t row = size_t(cs.iw * pin) * 4;
      ops::resizeRow(base + t.i0 * row, base + t.i1 * row, size_t(pin) * 4, t.w, xs.data(),
                     size_t(cs.ow), size_t(cs.c),
                     reinterpret_cast<char*>(out.data() + size_t(y * cs.ow * pout)),
                     size_t(pout) * 4);
    }
    for (int y = 0; y < cs.oh; ++y)
      for (int x = 0; x < cs.ow; ++x) {
        for (int k = 0; k < cs.c; ++k) {
          const float got = out[size_t((y * cs.ow + x) * pout + k)];
          const float want = resizeRef(in, cs.ih, cs.iw, cs.c, pin, cs.oy, cs.sy, cs.ox, cs.sx, y, x, k);
          CHECK(sameBits(got, want), "resize %dx%d->%dx%d at %d,%d,%d: %.9g want %.9g", cs.ih,
                cs.iw, cs.oh, cs.ow, y, x, k, double(got), double(want));
          if (failures > 20) return;
        }
        CHECK(out[size_t((y * cs.ow + x) * pout + cs.c)] == 1234.5f, "resize wrote into padding");
      }
  }
}

// ---- greater -----------------------------------------------------------------------------
static void testGreater() {
  std::mt19937 rng(4);
  std::vector<int32_t> a(200), b(200);
  for (auto& v : a) v = int32_t(rng() % 21) - 10;
  for (auto& v : b) v = int32_t(rng() % 21) - 10;
  a[0] = INT32_MIN; a[1] = INT32_MAX; b[2] = INT32_MIN; b[3] = INT32_MAX;
  for (ptrdiff_t sa : {0, 1, 2})
    for (ptrdiff_t sb : {0, 1, 2})
      for (size_t n = 0; n <= 40; ++n)
        for (size_t start = 0; start < 4; ++start) {
          std::vector<uint8_t> o(n + 2, 0x77);
          ops::greaterRow(a.data() + start, sa, b.data() + start, sb, o.data() + 1, n);
          for (size_t i = 0; i < n; ++i) {
            const uint8_t want = a[start + i * size_t(sa)] > b[start + i * size_t(sb)] ? 1 : 0;
            CHECK(o[i + 1] == want, "greater sa=%td sb=%td n=%zu i=%zu", sa, sb, n, i);
          }
          CHECK(o[0] == 0x77 && o[n + 1] == 0x77, "greater wrote outside the row");
          if (failures > 20) return;
        }
}

// ---- rows --------------------------------------------------------------------------------
// Rows<2> must visit exactly the elements a plain row-major walk does, in the same order.
static void testRows() {
  std::mt19937 rng(5);
  int cases = 0;
  for (int it = 0; it < 4000; ++it) {
    const int rank = int(rng() % 6);
    int64_t shape[6], s0[6], s1[6];
    for (int d = 0; d < rank; ++d) shape[d] = int64_t(rng() % 4) + (rng() % 5 == 0 ? 0 : 1);
    // strides: dense with random padding, some broadcast (0) for the second tensor
    int64_t e0 = 2, e1 = 4;
    for (int d = rank - 1; d >= 0; --d) {
      s0[d] = e0;
      s1[d] = rng() % 4 == 0 ? 0 : e1;
      e0 = e0 * shape[d] + (rng() % 3 == 0 ? 2 * int64_t(rng() % 3) : 0);
      e1 = e1 * shape[d] + (rng() % 3 == 0 ? 4 * int64_t(rng() % 3) : 0);
    }
    const int64_t* st[2] = {s0, s1};
    ops::Rows<2> rows;
    CHECK(rows.init(rank, shape, st), "init");
    // the plain walk
    std::vector<std::pair<int64_t, int64_t>> want;
    int64_t total = 1;
    for (int d = 0; d < rank; ++d) total *= shape[d];
    for (int64_t i = 0; i < total; ++i) {
      int64_t r = i, o0 = 0, o1 = 0;
      for (int d = rank - 1; d >= 0; --d) {
        const int64_t k = r % shape[d];
        r /= shape[d];
        o0 += k * s0[d];
        o1 += k * s1[d];
      }
      want.emplace_back(o0, o1);
    }
    CHECK(rows.rows() * rows.inner() == total, "rows %lld x %lld != %lld",
          (long long)rows.rows(), (long long)rows.inner(), (long long)total);
    // all rows, then a random sub-range
    for (int pass = 0; pass < 2; ++pass) {
      int64_t b = 0, e = rows.rows();
      if (pass == 1 && e > 0) {
        b = int64_t(rng() % uint64_t(e));
        e = b + int64_t(rng() % uint64_t(e - b + 1));
      }
      std::vector<std::pair<int64_t, int64_t>> got;
      rows.each(b, e, [&](const int64_t* off) {
        for (int64_t i = 0; i < rows.inner(); ++i)
          got.emplace_back(off[0] + i * rows.innerStride(0), off[1] + i * rows.innerStride(1));
      });
      const size_t from = size_t(b * rows.inner()), to = size_t(e * rows.inner());
      CHECK(got.size() == to - from, "visited %zu, want %zu", got.size(), to - from);
      for (size_t i = 0; i < got.size() && i + from < want.size(); ++i)
        CHECK(got[i] == want[from + i], "element %zu differs", from + i);
      for (int64_t r = b; r < e && pass == 0; ++r) {
        int64_t off[2];
        rows.offsets(r, off);
        CHECK(off[0] == want[size_t(r * rows.inner())].first &&
                  off[1] == want[size_t(r * rows.inner())].second, "offsets(%lld)", (long long)r);
      }
    }
    // element runs: any [b, e), split anywhere inside a row
    for (int pass = 0; pass < 3 && total > 0; ++pass) {
      const int64_t b = int64_t(rng() % uint64_t(total));
      const int64_t e = b + int64_t(rng() % uint64_t(total - b + 1));
      std::vector<std::pair<int64_t, int64_t>> got;
      rows.eachSpan(b, e, [&](const int64_t* off, int64_t n) {
        CHECK(n > 0 && n <= rows.inner(), "a run of %lld", (long long)n);
        for (int64_t i = 0; i < n; ++i)
          got.emplace_back(off[0] + i * rows.innerStride(0), off[1] + i * rows.innerStride(1));
      });
      CHECK(int64_t(got.size()) == e - b, "spans visited %zu, want %lld", got.size(),
            (long long)(e - b));
      for (size_t i = 0; i < got.size(); ++i)
        CHECK(got[i] == want[size_t(b) + i], "span element %lld differs", (long long)(b + i));
      if (b < total) {
        int64_t off[2];
        rows.elementOffsets(b, off);
        CHECK(off[0] == want[size_t(b)].first && off[1] == want[size_t(b)].second,
              "elementOffsets(%lld)", (long long)b);
      }
    }
    ++cases;
    if (failures > 20) return;
  }
  int64_t big[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
  const int64_t* st[2] = {big, big};
  ops::Rows<2> rows;
  CHECK(!rows.init(9, big, st), "a rank above the limit is refused");
  std::printf("rows: %d layouts\n", cases);
}

// ---- pool --------------------------------------------------------------------------------
struct Round {
  std::vector<std::atomic<int>> hits;
  std::atomic<uint32_t> wrongTag{0};
  explicit Round(uint32_t count) : hits(count) {}
};

static void testPool(int threads, int rounds) {
  auto* pool = new ops::WorkerPool(threads);   // lives until exit, as in the plugin
  std::mt19937 rng(2);
  for (int r = 0; r < rounds; ++r) {
    const uint32_t count = 1 + rng() % (r % 50 == 0 ? 2000 : 40);
    Round round(count);
    const bool ran = pool->run([](void* arg, uint32_t i) {
      auto& x = *static_cast<Round*>(arg);
      if (i < x.hits.size()) x.hits[i].fetch_add(1, std::memory_order_relaxed);
      else x.wrongTag.fetch_add(1);
    }, &round, count);
    CHECK(ran, "round %d refused", r);
    CHECK(round.wrongTag == 0, "round %d: an index out of range", r);
    for (uint32_t i = 0; i < count; ++i)
      CHECK(round.hits[i] == 1, "round %d: index %u ran %d times", r, i, round.hits[i].load());
    // sometimes long enough for the workers to go to sleep
    if (r % 1000 == 999) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if (failures > 20) return;
  }
  CHECK(pool->run([](void*, uint32_t) {}, nullptr, 0), "an empty round");
  CHECK(!pool->run([](void*, uint32_t) {}, nullptr, 0x10000), "a count that does not fit");
}

static void testBusyPool() {
  // Two callers at once (two models running in two threads): the second is told no at once
  // rather than made to wait, and the first is not disturbed.
  auto* pool = new ops::WorkerPool(3);
  std::atomic<int> ran{0}, refused{0};
  const auto caller = [&] {
    for (int r = 0; r < 20000; ++r) {
      std::atomic<int> n{0};
      if (pool->run([](void* a, uint32_t) { static_cast<std::atomic<int>*>(a)->fetch_add(1); }, &n, 16)) {
        CHECK(n == 16, "%d of 16 ran", n.load());
        ++ran;
      } else {
        CHECK(n == 0, "refused, but %d ran", n.load());
        ++refused;
      }
    }
  };
  std::thread a(caller), b(caller);
  a.join();
  b.join();
  CHECK(ran + refused == 40000, "%d + %d", ran.load(), refused.load());
  std::printf("busy pool: %d ran, %d refused\n", ran.load(), refused.load());
}

int main() {
  testQuantize();
  testDequantize();
  testResize();
  testGreater();
  testRows();
  for (int t : {1, 2, 3, 6}) testPool(t, 200000);
  testBusyPool();
  using ops::runtimeSupported;
  CHECK(runtimeSupported("3.13.6_(4.7.5 HBRT)"), "the runtime on the board images");
  CHECK(!runtimeSupported("3.7.3_(4.2.11 HBRT)"), "fails every graph there");
  CHECK(!runtimeSupported("3.16.0_(4.12.3 HBRT)"), "4.12");
  CHECK(!runtimeSupported(nullptr) && !runtimeSupported(""), "no version");
  std::printf("%s\n", failures ? "FAILED" : "ok");
  return failures != 0;
}
