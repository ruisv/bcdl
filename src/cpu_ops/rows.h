// Walking N same-shaped strided tensors row by row, for the kernels in plugin.cc.
//
// The runtime hands a CPU kernel tensors with byte strides: rows padded for the BPU, a
// constant laid out at its own pitch, a broadcast operand with stride 0. Rows<N> folds every
// dimension it can into the innermost one (where each tensor's stride lets it) and numbers
// what is left as rows, so a kernel sees "row r: n elements at these addresses, this far
// apart" and can split rows across threads.
//
// No SDK headers, so tests/test_cpu_ops.cc can build this alone.
#pragma once

#include <cstddef>
#include <cstdint>

namespace bcdl {
namespace cpu_ops {

template <int N>
class Rows {
 public:
  static constexpr int kMaxRank = 8;

  // `shape` has `rank` entries; strides[t] are tensor t's byte strides. Dimensions of size 1
  // are dropped; a size of 0 leaves no rows. False when the rank is out of range or a size
  // is negative.
  bool init(int64_t rank, const int64_t* shape, const int64_t* const* strides) {
    if (rank < 0 || rank > kMaxRank) return false;
    int n = 0;
    int64_t dims[kMaxRank];
    int64_t st[N][kMaxRank];
    count_ = 1;
    for (int64_t d = 0; d < rank; ++d) {
      if (shape[d] < 0) return false;
      if (shape[d] == 0) count_ = 0;
      if (shape[d] == 1) continue;
      dims[n] = shape[d];
      for (int t = 0; t < N; ++t) st[t][n] = strides[t][d];
      ++n;
    }
    // Merge each dimension into the one inside it when every tensor steps over the inner
    // dimension exactly: the pair then walks as one.
    int m = 0;
    for (int d = 0; d < n; ++d) {
      bool merge = m > 0;
      for (int t = 0; t < N && merge; ++t) merge = st[t][m - 1] == st[t][d] * dims[d];
      if (merge) {
        dims_[m - 1] *= dims[d];
        for (int t = 0; t < N; ++t) st_[t][m - 1] = st[t][d];
      } else {
        dims_[m] = dims[d];
        for (int t = 0; t < N; ++t) st_[t][m] = st[t][d];
        ++m;
      }
    }
    if (m == 0) {   // a single element
      dims_[0] = 1;
      for (int t = 0; t < N; ++t) st_[t][0] = 0;
      m = 1;
    }
    rank_ = m;
    if (count_ != 0) count_ = 1;
    for (int d = 0; d + 1 < rank_; ++d) count_ *= dims_[d];
    if (dims_[rank_ - 1] == 0) count_ = 0;
    return true;
  }

  int64_t rows() const { return count_; }
  int64_t inner() const { return dims_[rank_ - 1]; }
  int64_t innerStride(int t) const { return st_[t][rank_ - 1]; }

  // Byte offset of row `r`'s first element in each tensor.
  void offsets(int64_t r, int64_t* off) const {
    for (int t = 0; t < N; ++t) off[t] = 0;
    for (int d = rank_ - 2; d >= 0; --d) {
      const int64_t i = r % dims_[d];
      r /= dims_[d];
      for (int t = 0; t < N; ++t) off[t] += i * st_[t][d];
    }
  }

  // Byte offset of element `e` (row-major over all rows) in each tensor.
  void elementOffsets(int64_t e, int64_t* off) const {
    offsets(e / inner(), off);
    for (int t = 0; t < N; ++t) off[t] += (e % inner()) * innerStride(t);
  }

  // Visit elements [begin, end) (row-major over all rows) as runs within one row:
  // fn(off, n) with each tensor's byte offset of the run's first element. Lets a long row
  // be split across threads.
  template <typename Fn>
  void eachSpan(int64_t begin, int64_t end, Fn&& fn) const {
    if (begin >= end) return;
    const int64_t n = inner();
    const int64_t r0 = begin / n, r1 = (end - 1) / n + 1;
    int64_t r = r0;
    each(r0, r1, [&](const int64_t* off) {
      const int64_t lo = r == r0 ? begin - r0 * n : 0;
      const int64_t hi = r == r1 - 1 ? end - r * n : n;
      int64_t o[N];
      for (int t = 0; t < N; ++t) o[t] = off[t] + lo * st_[t][rank_ - 1];
      fn(static_cast<const int64_t*>(o), hi - lo);
      ++r;
    });
  }

  // Visit rows [begin, end): fn(off) with each tensor's byte offset of the row.
  template <typename Fn>
  void each(int64_t begin, int64_t end, Fn&& fn) const {
    if (begin >= end) return;
    int64_t idx[kMaxRank] = {};
    int64_t off[N];
    {
      int64_t r = begin;
      for (int d = rank_ - 2; d >= 0; --d) {
        idx[d] = r % dims_[d];
        r /= dims_[d];
      }
      offsets(begin, off);
    }
    for (int64_t r = begin;;) {
      fn(static_cast<const int64_t*>(off));
      if (++r == end) return;
      // odometer: step the innermost outer dimension, carry outward
      for (int d = rank_ - 2; d >= 0; --d) {
        for (int t = 0; t < N; ++t) off[t] += st_[t][d];
        if (++idx[d] < dims_[d]) break;
        for (int t = 0; t < N; ++t) off[t] -= idx[d] * st_[t][d];
        idx[d] = 0;
      }
    }
  }

 private:
  int rank_ = 1;
  int64_t dims_[kMaxRank] = {1};
  int64_t st_[N][kMaxRank] = {};
  int64_t count_ = 1;
};

}  // namespace cpu_ops
}  // namespace bcdl
