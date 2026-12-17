// Internal: SysMem allocations that a runtime is using (sys_mem_pins.cc).
//
// A model reads its inputs and writes its outputs where they are, in SysMem
// allocations — the Engine's own buffers, or a caller's (a decoded frame bound with
// Engine::bindInput). Two things follow:
//
//   * the BPU runtime shared with BLLM (bpurt) needs each allocation mapped for the BPU, which costs
//     a driver call. bpuBuffer() maps an allocation once and keeps the mapping until
//     the SysMem is freed, so binding the same frame buffer again is free.
//   * A runtime may still hold an allocation when its SysMem is destroyed (a caller
//     frees a frame right after binding it). pinSysMem() keeps the memory alive past
//     that: SysMem's destructor leaves the free to whoever holds the allocation last,
//     so the BPU never reads freed or reused memory.
#pragma once

#include <memory>

#include "bcdl/core/sys_mem.h"

namespace bpurt {
class Buffer;
}

namespace bcdl {
namespace detail {

/// Keep the allocation behind `mem` alive while the returned handle is held, also past
/// `mem`'s own destruction.
std::shared_ptr<void> pinSysMem(const SysMem& mem);

/// The bpurt Buffer that maps all of `mem`'s allocation for the BPU. Made on first use and
/// cached until `mem` is freed; it holds a pin. Cache maintenance goes through
/// hbUCPMemFlush, as SysMem's own does.
std::shared_ptr<bpurt::Buffer> bpuBuffer(const SysMem& mem);

/// For SysMem's destructor: true when the allocation is pinned. The registry then frees it
/// once the last holder lets go, and the caller must not free it itself.
bool handOffPinnedFree(const hbUCPSysMem& mem) noexcept;

}  // namespace detail
}  // namespace bcdl
