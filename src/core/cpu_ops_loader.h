// Internal: model loading with BCDL's CPU kernels switched on (cpu_ops_loader.cc).
#pragma once

#include <cstdint>
#include <string>

#include "hobot/dnn/hb_dnn.h"

namespace bcdl {
namespace detail {

// hbDNNInitializeFromFiles, with enableCpuOps() run first. Every model BCDL loads goes
// through here.
int32_t loadHbmFiles(hbDNNPackedHandle_t* out, const char** files, int32_t count);

std::string cpuOpsStatus();   // RuntimeInfo::cpu_ops

}  // namespace detail
}  // namespace bcdl
