#pragma once

#include "minixla.hpp"
#include <optional>

namespace minixla {

struct LLVMBuffer {
    TensorSpec spec;
    std::optional<std::string> inputName;
    std::vector<std::string> outputNames;
};

struct LLVMModule {
    std::string ir;
    // minixla_run(float** buffers) takes one address per slot, in this order
    std::vector<LLVMBuffer> buffers;
};

LLVMModule emitLLVM(const Program& program);

} // namespace minixla
