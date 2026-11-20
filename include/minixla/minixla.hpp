#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace minixla {

// a vector's length is its whole shape for this milestone
struct TensorSpec {
    std::size_t length;
    bool operator==(const TensorSpec&) const = default;
};

using Tensor = std::vector<float>;
using Bindings = std::map<std::string, Tensor>;
using Results = std::map<std::string, Tensor>;

namespace detail {
const Tensor& bindInput(const Bindings& inputs, const std::string& name, TensorSpec spec);
}

} // namespace minixla
