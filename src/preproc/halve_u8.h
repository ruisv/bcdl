#pragma once

#include <cstddef>
#include <cstdint>

namespace bcdl {

/// True when a (sw x sh) -> (dw x dh) resize is exactly 2:1 on both axes.
inline bool isHalving(int sw, int sh, int dw, int dh) {
  return dw > 0 && dh > 0 && sw == 2 * dw && sh == 2 * dh;
}

/// Exactly-2:1 downscale of an interleaved U8 image with `cn` channels (1-4): each
/// output is the mean of its 2x2 source block, rounded half up. That is the exact
/// value of half-pixel-centre bilinear interpolation at this ratio.
///
/// This replaces cv::resize(INTER_LINEAR) at 2:1, where OpenCV's result depends on
/// the channel count and the build:
///  - conda-forge's aarch64 OpenCV 5.0 (on an RDK S100P) rounds 2- and 3-channel
///    images twice: it averages vertical pairs and rounds, then averages horizontal
///    pairs and rounds again. The result is one level high on 37.5% of random samples.
///    1- and 4-channel images come out exact.
///  - x86 OpenCV (4.5 to 5.0) is exact for 1, 3 and 4 channels, and rounds half to
///    even for 2.
/// So on the board cv::resize puts NV12 chroma one level high, and a BGR letterbox
/// does not match the same letterbox on an x86 host, where models are calibrated.
///
/// The source is 2*dw x 2*dh. Strides are in bytes. Rows are split over OpenCV's
/// threads when OpenCV is built in.
void halveU8(const uint8_t* src, std::size_t srcStride, uint8_t* dst, std::size_t dstStride,
             int dw, int dh, int cn);

}  // namespace bcdl
