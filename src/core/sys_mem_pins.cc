#include "core/sys_mem_pins.h"

#include <bpurt/runtime.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

#include "bcdl/core/status.h"
#include "hobot/hb_ucp_sys.h"

namespace bcdl {
namespace detail {

namespace {

// One allocation. Freed here, not by its SysMem, once the SysMem has been destroyed while
// something still held this.
struct Alloc {
  hbUCPSysMem mem{};
  bool cached = true;
  std::atomic<bool> orphaned{false};

  Alloc(const hbUCPSysMem& m, bool c) : mem(m), cached(c) {}
  ~Alloc() {
    if (orphaned.load()) hbUCPFree(&mem);
  }
  Alloc(const Alloc&) = delete;
  Alloc& operator=(const Alloc&) = delete;

  // hbUCPMemFlush on part of the allocation. It works on any range of a known buffer
  // (the codecs flush single planes the same way).
  void flush(uint64_t offset, uint64_t length, int32_t flag) const {
    if (!cached || offset >= mem.memSize) return;
    hbUCPSysMem r{};
    r.phyAddr = mem.phyAddr + offset;
    r.virAddr = static_cast<char*>(mem.virAddr) + offset;
    r.memSize = std::min<uint64_t>(length, mem.memSize - offset);
    // Called from inside a run; nothing useful can be done about a failure there, and the
    // calls cannot fail on memory this allocator handed out.
    (void)hbUCPMemFlush(&r, flag);
  }
};

// Declared in this order so that the mapping goes before the memory it maps.
struct Entry {
  std::shared_ptr<Alloc> alloc;
  std::shared_ptr<bpurt::Buffer> buffer;
};

struct Registry {
  std::mutex m;
  std::unordered_map<const void*, Entry> live;   // by the allocation's CPU address
};

Registry& registry() {
  static auto* r = new Registry;   // never destroyed: SysMems may be freed during exit
  return *r;
}

// The registry's record of `mem`, created on first use. Call with the lock held.
Entry& entryFor(Registry& r, const SysMem& mem) {
  if (!mem.valid()) throw Error(-1, "BCDL: binding an empty SysMem");
  Entry& e = r.live[mem.data()];
  if (!e.alloc) {
    e.alloc = std::make_shared<Alloc>(mem.raw(), mem.cached());
  } else if (e.alloc->mem.memSize != mem.size() || e.alloc->mem.phyAddr != mem.phyAddr()) {
    throw Error(-1, "BCDL: internal: a SysMem at a recorded address has another size");
  }
  return e;
}

}  // namespace

std::shared_ptr<void> pinSysMem(const SysMem& mem) {
  Registry& r = registry();
  std::lock_guard<std::mutex> l(r.m);
  return entryFor(r, mem).alloc;
}

std::shared_ptr<bpurt::Buffer> bpuBuffer(const SysMem& mem) {
  Registry& r = registry();
  std::lock_guard<std::mutex> l(r.m);
  Entry& e = entryFor(r, mem);
  if (e.buffer) return e.buffer;
  std::shared_ptr<Alloc> a = e.alloc;
  bpurt::ExternalMemory x;
  x.data = a->mem.virAddr;
  x.size = a->mem.memSize;
  // The lambdas hold the allocation, so it outlives the mapping.
  x.clean = [a](uint64_t off, uint64_t len) { a->flush(off, len, HB_SYS_MEM_CACHE_CLEAN); };
  x.invalidate = [a](uint64_t off, uint64_t len) {
    a->flush(off, len, HB_SYS_MEM_CACHE_INVALIDATE);
  };
  try {
    e.buffer = bpurt::Buffer::wrap(std::move(x));
  } catch (const std::exception& ex) {
    throw Error(-1, std::string("BCDL: mapping a SysMem for the BPU failed: ") + ex.what());
  }
  return e.buffer;
}

bool handOffPinnedFree(const hbUCPSysMem& mem) noexcept {
  Entry gone;
  {
    Registry& r = registry();
    std::lock_guard<std::mutex> l(r.m);
    auto it = r.live.find(mem.virAddr);
    if (it == r.live.end()) return false;
    gone = std::move(it->second);
    r.live.erase(it);
    gone.alloc->orphaned.store(true);
  }
  // `gone` lets go here, outside the lock: the mapping is undone and the memory freed now,
  // unless a graph or an Engine binding still holds them — then when that lets go.
  return true;
}

}  // namespace detail
}  // namespace bcdl
