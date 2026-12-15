// The arithmetic of libbcdl_cpu_ops.so, one row at a time.
//
// Each function reproduces the hobot runtime's own kernel bit for bit — same operations,
// same order, same rounding — so swapping kernels changes the speed of a graph and nothing
// else. The formulas were established by calling the runtime's kernels directly on inputs
// built to tell the candidates apart (ties, near-ties, saturation, inf and NaN, scales whose
// float and double reciprocals differ); tests/test_cpu_ops.py repeats that comparison on the
// board. Floating-point contraction must stay off (-ffp-contract=off): a fused multiply-add
// rounds once where the runtime rounds twice.
//
// No SDK headers, so tests/test_cpu_ops.cc can build this alone.
#pragma once

#include <arm_neon.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace bcdl {
namespace cpu_ops {

// ---- quant::quantize, f32 -> s16, one scale, zero point 0 --------------------------------
//   y = saturate_s16(round_half_even(x * float(1 / scale)))
// The reciprocal is taken in double and rounded to float once; the product is a float
// product. NaN gives 0, +-inf the range ends.
inline float quantizeMultiplier(double scale) { return static_cast<float>(1.0 / scale); }

inline int16_t quantizeOne(float x, float mul) {
  return vqmovns_s32(vcvtns_s32_f32(x * mul));
}

inline void quantizeRow(const float* x, int16_t* y, size_t n, float mul) {
  const float32x4_t m = vdupq_n_f32(mul);
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), m));
    const int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), m));
    const int32x4_t c = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), m));
    const int32x4_t d = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), m));
    vst1q_s16(y + i, vcombine_s16(vqmovn_s32(a), vqmovn_s32(b)));
    vst1q_s16(y + i + 8, vcombine_s16(vqmovn_s32(c), vqmovn_s32(d)));
  }
  for (; i + 4 <= n; i += 4)
    vst1_s16(y + i, vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), m))));
  for (; i < n; ++i) y[i] = quantizeOne(x[i], mul);
}

// ---- quant::dequantize, s16 -> f32, one scale, zero point 0 ------------------------------
//   y = float(x) * float(scale)
inline void dequantizeRow(const int16_t* x, float* y, size_t n, float scale) {
  const float32x4_t s = vdupq_n_f32(scale);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const int16x8_t v = vld1q_s16(x + i);
    vst1q_f32(y + i, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), s));
    vst1q_f32(y + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(v)), s));
  }
  for (; i < n; ++i) y[i] = static_cast<float>(x[i]) * scale;
}

// ---- native::Resize2dBilinearNHWC, f32, edge pixels repeated -----------------------------
// Source coordinate of output index o: offset + step * o, taken in double. Its integer part
// picks the two neighbours (clamped into the image), its fraction, rounded to float, is the
// weight. The blend is two lerps along x, then one along y:
//   top = a + (b - a) * wx,  bottom = c + (d - c) * wx,  out = top + (bottom - top) * wy
struct Tap {
  int32_t i0, i1;   // neighbours, already clamped
  float w;          // weight of i1
};

inline Tap resizeTap(double offset, double step, int64_t o, int64_t inSize) {
  const double f = offset + step * static_cast<double>(o);
  const double lo = std::floor(f);
  const int64_t k = static_cast<int64_t>(lo);
  const auto clamp = [inSize](int64_t v) {
    return static_cast<int32_t>(v < 0 ? 0 : v >= inSize ? inSize - 1 : v);
  };
  return Tap{clamp(k), clamp(k + 1), static_cast<float>(f - lo)};
}

// One output row: `r0`/`r1` are the two source rows, `xs` the taps along x, `c` channels.
// Pixels are `inPix` / `outPix` bytes apart, channels are contiguous.
inline void resizeRow(const char* r0, const char* r1, size_t inPix, float wy, const Tap* xs,
                      size_t width, size_t c, char* out, size_t outPix) {
  const float32x4_t vy = vdupq_n_f32(wy);
  for (size_t x = 0; x < width; ++x) {
    const Tap t = xs[x];
    const float* a = reinterpret_cast<const float*>(r0 + t.i0 * inPix);
    const float* b = reinterpret_cast<const float*>(r0 + t.i1 * inPix);
    const float* cc = reinterpret_cast<const float*>(r1 + t.i0 * inPix);
    const float* d = reinterpret_cast<const float*>(r1 + t.i1 * inPix);
    float* q = reinterpret_cast<float*>(out + x * outPix);
    const float32x4_t vx = vdupq_n_f32(t.w);
    size_t k = 0;
    for (; k + 4 <= c; k += 4) {
      const float32x4_t va = vld1q_f32(a + k), vc = vld1q_f32(cc + k);
      const float32x4_t top = vaddq_f32(va, vmulq_f32(vsubq_f32(vld1q_f32(b + k), va), vx));
      const float32x4_t bot = vaddq_f32(vc, vmulq_f32(vsubq_f32(vld1q_f32(d + k), vc), vx));
      vst1q_f32(q + k, vaddq_f32(top, vmulq_f32(vsubq_f32(bot, top), vy)));
    }
    for (; k < c; ++k) {
      const float top = a[k] + (b[k] - a[k]) * t.w;
      const float bot = cc[k] + (d[k] - cc[k]) * t.w;
      q[k] = top + (bot - top) * wy;
    }
  }
}

// ---- native::Greater, si32 -> bool (one byte, 0 or 1) ------------------------------------
// out[i] = a[i * sa] > b[i * sb] for i < n; sa and sb are element strides, 0 to broadcast.
inline void greaterRow(const int32_t* a, ptrdiff_t sa, const int32_t* b, ptrdiff_t sb,
                       uint8_t* out, size_t n) {
  size_t i = 0;
  if (sa == 0 && sb == 1) {
    const int32x4_t va = vdupq_n_s32(a[0]);
    const uint8x8_t one = vdup_n_u8(1);
    for (; i + 8 <= n; i += 8) {
      const uint16x8_t m = vcombine_u16(vmovn_u32(vcgtq_s32(va, vld1q_s32(b + i))),
                                        vmovn_u32(vcgtq_s32(va, vld1q_s32(b + i + 4))));
      vst1_u8(out + i, vand_u8(vmovn_u16(m), one));
    }
  } else if (sa == 1 && sb == 0) {
    const int32x4_t vb = vdupq_n_s32(b[0]);
    const uint8x8_t one = vdup_n_u8(1);
    for (; i + 8 <= n; i += 8) {
      const uint16x8_t m = vcombine_u16(vmovn_u32(vcgtq_s32(vld1q_s32(a + i), vb)),
                                        vmovn_u32(vcgtq_s32(vld1q_s32(a + i + 4), vb)));
      vst1_u8(out + i, vand_u8(vmovn_u16(m), one));
    }
  } else if (sa == 1 && sb == 1) {
    const uint8x8_t one = vdup_n_u8(1);
    for (; i + 8 <= n; i += 8) {
      const uint16x8_t m = vcombine_u16(vmovn_u32(vcgtq_s32(vld1q_s32(a + i), vld1q_s32(b + i))),
                                        vmovn_u32(vcgtq_s32(vld1q_s32(a + i + 4), vld1q_s32(b + i + 4))));
      vst1_u8(out + i, vand_u8(vmovn_u16(m), one));
    }
  }
  for (; i < n; ++i) out[i] = a[static_cast<ptrdiff_t>(i) * sa] > b[static_cast<ptrdiff_t>(i) * sb];
}

}  // namespace cpu_ops
}  // namespace bcdl
