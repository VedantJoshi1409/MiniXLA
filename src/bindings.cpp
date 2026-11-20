#include <minixla/minixla.hpp>
#include <stdexcept>

namespace minixla::detail {

const Tensor& bindInput(const Bindings& inputs, const std::string& name, TensorSpec spec) {
    const auto it = inputs.find(name);
    if (it == inputs.end()) {
        throw std::invalid_argument("missing input '" + name + "'");
    }
    // check the shape before reading values
    if (it->second.size() != spec.length) {
        throw std::invalid_argument("input '" + name + "': expected length " +
            std::to_string(spec.length) + ", got " + std::to_string(it->second.size()));
    }
    return it->second;
}

} // namespace minixla::detail
