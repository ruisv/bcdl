// enableCpuOps(): points the hobot runtime at libbcdl_cpu_ops.so (src/cpu_ops/plugin.cc).
//
// The runtime reads HB_NN_CUSTOM_LIB_PATH (files separated by ':') once, when the first
// model of the process is loaded. So our entry has to be in the variable before that load,
// and is taken out again after it. Another library may do the same for kernels of its own
// (BLLM does), before or after us: each adds and removes only its own entry, so whichever
// of them loads the first model, the runtime sees all of them, and the variable ends up as
// the user left it.
#include "core/cpu_ops_loader.h"

#include <dlfcn.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "bcdl/core/runtime.h"
#include "cpu_ops/runtime_version.h"

namespace bcdl {
namespace {

constexpr const char* kEnv = "HB_NN_CUSTOM_LIB_PATH";

struct CpuOps {
  std::mutex m;
  bool asked = false;     // enableCpuOps() has run
  bool pending = false;   // our entry is in the variable and no model has loaded since
  bool added = false;     // we put it there (it was not listed already)
  bool hadEnv = false;    // the variable was set when we found it
  std::string library;    // what we asked the runtime to load; empty = nothing
  std::string off;        // why the kernels are not in use
};
CpuOps& cpuOps() {
  static auto* s = new CpuOps;
  return *s;
}

// Held across the first model load, so no other thread edits the variable while the runtime
// reads it.
std::mutex& firstLoad() {
  static auto* m = new std::mutex;
  return *m;
}

std::vector<std::string> splitList(const std::string& v) {
  std::vector<std::string> out;
  size_t b = 0;
  for (;;) {
    const size_t e = v.find(':', b);
    out.push_back(v.substr(b, e == std::string::npos ? std::string::npos : e - b));
    if (e == std::string::npos) return out;
    b = e + 1;
  }
}

// Beside libbcdl.so, which is where the build tree, `cmake --install`, the conda package
// and the wheel all put it. BCDL_CPU_OPS_LIB names another file.
std::string findLibrary() {
  if (const char* e = std::getenv("BCDL_CPU_OPS_LIB")) return access(e, R_OK) == 0 ? e : "";
  Dl_info dl{};
  if (dladdr(reinterpret_cast<void*>(&findLibrary), &dl) == 0 || !dl.dli_fname) return {};
  const std::string self = dl.dli_fname;
  const size_t slash = self.rfind('/');
  const std::string path =
      (slash == std::string::npos ? std::string(".") : self.substr(0, slash)) +
      "/libbcdl_cpu_ops.so";
  return access(path.c_str(), R_OK) == 0 ? path : "";
}

bool isMapped(const std::string& library) {
  if (library.empty()) return false;
  void* h = dlopen(library.c_str(), RTLD_LAZY | RTLD_NOLOAD);
  if (h) dlclose(h);
  return h != nullptr;
}

// Take our entry back out of the variable, leaving whatever else is in it now.
void removeOurEntry(CpuOps& s) {
  s.pending = false;
  if (!s.added) return;
  s.added = false;
  const char* now = std::getenv(kEnv);
  if (now == nullptr) return;
  std::vector<std::string> parts = splitList(now);
  for (size_t i = parts.size(); i-- > 0;) {
    if (parts[i] == s.library) {
      parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(i));
      break;
    }
  }
  if (parts.empty() || (parts.size() == 1 && parts[0].empty())) {
    // An empty value makes the runtime throw, so only put one back if it was there.
    if (s.hadEnv) setenv(kEnv, "", 1); else unsetenv(kEnv);
    return;
  }
  std::string v = parts[0];
  for (size_t i = 1; i < parts.size(); ++i) v += ":" + parts[i];
  setenv(kEnv, v.c_str(), 1);
}

}  // namespace

void enableCpuOps() {
  CpuOps& s = cpuOps();
  std::lock_guard<std::mutex> l(s.m);
  if (s.asked) return;
  s.asked = true;
  const char* mode = std::getenv("BCDL_CPU_OPS");
  if (mode && (std::strcmp(mode, "0") == 0 || std::strcmp(mode, "off") == 0)) {
    s.off = std::string("BCDL_CPU_OPS=") + mode;
    return;
  }
  if (!cpu_ops::runtimeSupported(hbDNNGetVersion())) {
    s.off = "not tested with this hobot runtime";
    return;
  }
  const std::string lib = findLibrary();
  if (lib.empty()) {
    s.off = "libbcdl_cpu_ops.so not installed";
    return;
  }
  s.library = lib;
  const char* old = std::getenv(kEnv);
  s.hadEnv = old != nullptr;
  const std::string cur = old ? old : "";
  for (const std::string& p : splitList(cur))
    if (p == lib) return;   // already listed: nothing to add, nothing to take out
  setenv(kEnv, (cur.empty() ? lib : cur + ":" + lib).c_str(), 1);
  s.added = true;
  s.pending = true;
}

namespace detail {

int32_t loadHbmFiles(hbDNNPackedHandle_t* out, const char** files, int32_t count) {
  enableCpuOps();
  CpuOps& s = cpuOps();
  bool first;
  {
    std::lock_guard<std::mutex> l(s.m);
    first = s.pending;
  }
  std::unique_lock<std::mutex> serial(firstLoad(), std::defer_lock);
  if (first) serial.lock();
  const int32_t rc = hbDNNInitializeFromFiles(out, files, count);
  std::lock_guard<std::mutex> l(s.m);
  if (s.pending && (rc == 0 || isMapped(s.library))) {
    if (!isMapped(s.library))
      s.off = "another library loaded a model in this process first; call "
              "bcdl::enableCpuOps() (Python: import bcdl) before it does";
    removeOurEntry(s);
  }
  return rc;
}

std::string cpuOpsStatus() {
  CpuOps& s = cpuOps();
  std::lock_guard<std::mutex> l(s.m);
  if (isMapped(s.library)) return "on";
  if (!s.off.empty()) return "off: " + s.off;
  return "off: no model loaded yet";
}

}  // namespace detail
}  // namespace bcdl
