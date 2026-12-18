#include "preproc/halve_u8.h"

#ifdef BCDL_HAVE_OPENCV
#include <opencv2/core.hpp>  // cv::parallel_for_
#endif

#include <algorithm>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "bcdl/core/status.h"

namespace bcdl {
namespace {

#if defined(__ARM_NEON)
// De-interleaving load of 16 pixels and interleaving store of 8, per channel count.
template <int CN>
struct Lanes;
template <>
struct Lanes<2> {
  static uint8x16x2_t load(const uint8_t* p) { return vld2q_u8(p); }
  static void store(uint8_t* p, uint8x8x2_t v) { vst2_u8(p, v); }
  using Out = uint8x8x2_t;
};
template <>
struct Lanes<3> {
  static uint8x16x3_t load(const uint8_t* p) { return vld3q_u8(p); }
  static void store(uint8_t* p, uint8x8x3_t v) { vst3_u8(p, v); }
  using Out = uint8x8x3_t;
};
template <>
struct Lanes<4> {
  static uint8x16x4_t load(const uint8_t* p) { return vld4q_u8(p); }
  static void store(uint8_t* p, uint8x8x4_t v) { vst4_u8(p, v); }
  using Out = uint8x8x4_t;
};

// 2x2 block sum of 16 source pixels (two rows) -> 8 means, rounded half up.
inline uint8x8_t mean2x2(uint8x16_t top, uint8x16_t bottom) {
  return vrshrn_n_u16(vpadalq_u8(vpaddlq_u8(top), bottom), 2);
}
#endif

template <int CN>
void halveRow(const uint8_t* r0, const uint8_t* r1, uint8_t* d, int dw) {
  int x = 0;
#if defined(__ARM_NEON)
  if constexpr (CN == 1) {
    for (; x + 16 <= dw; x += 16) {
      const uint8x8_t lo = mean2x2(vld1q_u8(r0 + 2 * x), vld1q_u8(r1 + 2 * x));
      const uint8x8_t hi = mean2x2(vld1q_u8(r0 + 2 * x + 16), vld1q_u8(r1 + 2 * x + 16));
      vst1q_u8(d + x, vcombine_u8(lo, hi));
    }
  } else {
    for (; x + 8 <= dw; x += 8) {
      const auto a = Lanes<CN>::load(r0 + 2 * x * CN);
      const auto b = Lanes<CN>::load(r1 + 2 * x * CN);
      typename Lanes<CN>::Out o;
      for (int c = 0; c < CN; ++c) o.val[c] = mean2x2(a.val[c], b.val[c]);
      Lanes<CN>::store(d + x * CN, o);
    }
  }
#endif
  for (; x < dw; ++x) {
    const int s = 2 * x * CN;
    for (int c = 0; c < CN; ++c) {
      d[x * CN + c] = static_cast<uint8_t>(
          (r0[s + c] + r0[s + CN + c] + r1[s + c] + r1[s + CN + c] + 2) >> 2);
    }
  }
}

template <int CN>
void halveRows(const uint8_t* src, std::size_t srcStride, uint8_t* dst, std::size_t dstStride,
               int dw, int y0, int y1) {
  for (int y = y0; y < y1; ++y) {
    const uint8_t* r0 = src + static_cast<std::size_t>(2 * y) * srcStride;
    halveRow<CN>(r0, r0 + srcStride, dst + static_cast<std::size_t>(y) * dstStride, dw);
  }
}

}  // namespace

void halveU8(const uint8_t* src, std::size_t srcStride, uint8_t* dst, std::size_t dstStride,
             int dw, int dh, int cn) {
  if (dw <= 0 || dh <= 0) return;
  using RowsFn = void (*)(const uint8_t*, std::size_t, uint8_t*, std::size_t, int, int, int);
  RowsFn rows = nullptr;
  switch (cn) {
    case 1: rows = halveRows<1>; break;
    case 2: rows = halveRows<2>; break;
    case 3: rows = halveRows<3>; break;
    case 4: rows = halveRows<4>; break;
    default: throw Error(-1, "halveU8: 1 to 4 channels");
  }
#ifdef BCDL_HAVE_OPENCV
  cv::parallel_for_(
      cv::Range(0, dh),
      [&](const cv::Range& r) { rows(src, srcStride, dst, dstStride, dw, r.start, r.end); },
      std::max(1.0, static_cast<double>(dh) * dw * cn / 65536.0));
#else
  rows(src, srcStride, dst, dstStride, dw, 0, dh);
#endif
}

}  // namespace bcdl
