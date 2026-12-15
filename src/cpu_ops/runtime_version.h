// Which hobot runtimes libbcdl_cpu_ops.so may register kernels with.
#pragma once

#include <cstdlib>
#include <cstring>

namespace bcdl {
namespace cpu_ops {

// `version` is hbDNNGetVersion(), e.g. "3.13.6_(4.7.5 HBRT)". HBRT 4.7 is what the RDK
// S100/S100P (OS 4.0.5) and S600 (OS 5.1) images ship. The kernel interface is the runtime's
// own and has changed between releases: on HBRT 4.2 a kernel library loads and the graph then
// fails, on 4.12 it loads and is ignored. So others are refused, not assumed.
// BCDL_CPU_OPS=force skips the check, to try a new one.
inline bool runtimeSupported(const char* version) {
  const char* mode = std::getenv("BCDL_CPU_OPS");
  if (mode && std::strcmp(mode, "force") == 0) return true;
  return version && std::strstr(version, "(4.7.") != nullptr;
}

}  // namespace cpu_ops
}  // namespace bcdl
