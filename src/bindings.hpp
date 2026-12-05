#pragma once

#include <minixla/minixla.hpp>

namespace minixla::detail {

// caller keeps the bindings alive while reading this vector
const Tensor& bindInput(const Bindings& inputs, const std::string& name, TensorSpec spec);

} // namespace minixla::detail
