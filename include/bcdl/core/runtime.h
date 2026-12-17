#pragma once

#include <string>

namespace bcdl {

/// The runtimes this process actually loaded.
///
/// Models run on bpurt, the BPU runtime BCDL and BLLM share, unless BCDL_RUNTIME=dnn or bpurt
/// cannot run a file — those run on the vendor's libdnn (Engine::runtime() says
/// which an Engine uses). BCDL does not ship the hobot SDK: it links against the
/// copy that came with the board's OS image, so libdnn and the driver library
/// always match the board's firmware and BPU. When results look wrong on one
/// board but not another, these fields say what was in play — in particular
/// `dnn_library`, the file libdnn was resolved from (normally under
/// /usr/hobot/lib; anything else means another copy is shadowing the board's).
struct RuntimeInfo {
  std::string dnn_version;  ///< hbDNNGetVersion()
  std::string ucp_version;  ///< hbUCPGetVersion()
  std::string soc_name;     ///< hbUCPGetSocName(), e.g. "D-Robotics RDK S100P V1P0"
  std::string dnn_library;  ///< path libdnn was loaded from ("" if unknown)
  std::string cpu_ops;      ///< BCDL's CPU kernels for libdnn: "on", or "off: <why>" (enableCpuOps())
  std::string bpurt_version;  ///< bpurt::version() of the libbpurt loaded, e.g. "0.1.0"
  std::string bpurt_library;  ///< path libbpurt was loaded from ("" if unknown)
  /// BCDL_RUNTIME as new Engines read it: "auto" (bpurt, libdnn for the files it
  /// refuses — the default), "bpurt" (no fallback), "dnn", or "invalid: <value>".
  std::string bcdl_runtime;
};

/// Query the loaded hobot runtime. Cheap; safe to call before any Engine exists.
RuntimeInfo runtimeInfo();

/// Use BCDL's own kernels for the operators a graph leaves on the CPU, in models that run
/// on libdnn (bpurt has kernels of its own, with the same results).
///
/// Some compiled models run part of the graph on the CPU, and libdnn does that on
/// one core: LingBot depth refinement spends 40% of a frame upsampling, the PointPillars
/// voxel encoder and backbone over 90% converting and scattering. BCDL's kernels give the
/// same results bit for bit, faster and on more than one core. BCDL calls this before it
/// loads its first model, so there is normally nothing to do. The runtime picks its
/// kernels up once per process, at the first model load, so in a program where another
/// library loads a model first, call this before that (in Python, `import bcdl` does).
///
/// Without effect — the runtime's kernels stay — when the library is not installed, on a
/// hobot runtime it was not tested with, or with BCDL_CPU_OPS=0 in the environment.
/// runtimeInfo().cpu_ops says which. BCDL_CPU_OPS_THREADS sets the cores used (default 2,
/// or 4 on a board with 12 cores or more).
void enableCpuOps();

}  // namespace bcdl
