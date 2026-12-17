#include "bcdl/core/runtime.h"

#include <bpurt/runtime.h>
#include <dlfcn.h>

#include <cstdlib>
#include <exception>

#include "backend/runtime_backend.h"
#include "core/cpu_ops_loader.h"
#include "hobot/dnn/hb_dnn.h"
#include "hobot/hb_ucp.h"

namespace bcdl {

namespace {
std::string orEmpty(const char* s) { return s ? s : ""; }
}  // namespace

RuntimeInfo runtimeInfo() {
  RuntimeInfo info;
  info.dnn_version = orEmpty(hbDNNGetVersion());
  info.ucp_version = orEmpty(hbUCPGetVersion());
  info.soc_name = orEmpty(hbUCPGetSocName());
  // Ask the dynamic linker which file provided the libdnn symbol we call.
  Dl_info dl{};
  if (dladdr(reinterpret_cast<void*>(&hbDNNGetVersion), &dl) != 0) {
    info.dnn_library = orEmpty(dl.dli_fname);
  }
  info.cpu_ops = detail::cpuOpsStatus();
  info.bpurt_version = orEmpty(bpurt::version());
  Dl_info bl{};
  if (dladdr(reinterpret_cast<void*>(&bpurt::allocatedBytes), &bl) != 0) {
    info.bpurt_library = orEmpty(bl.dli_fname);
  }
  try {
    switch (detail::runtimeChoice()) {
      case detail::RuntimeChoice::kAuto: info.bcdl_runtime = "auto"; break;
      case detail::RuntimeChoice::kBpurt: info.bcdl_runtime = "bpurt"; break;
      case detail::RuntimeChoice::kDnn: info.bcdl_runtime = "dnn"; break;
    }
  } catch (const std::exception&) {
    const char* v = std::getenv("BCDL_RUNTIME");
    info.bcdl_runtime = std::string("invalid: ") + (v ? v : "");
  }
  return info;
}

}  // namespace bcdl
