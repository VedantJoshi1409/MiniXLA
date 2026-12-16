module minixla;
import <stdexcept>;
import <string>;

namespace minixla::detail {

const Tensor& bindInput(const Bindings& inputs, const std::string& name, TensorSpec spec) {
    const auto it = inputs.find(name);
    if (it == inputs.end()) {
        throw std::invalid_argument("missing input '" + name + "'");
    }
    // check the shape before reading values
    if (it->second.spec() != spec && it->second.spec().rank() == 1 && spec.rank() == 1) {
        throw std::invalid_argument("input '" + name + "': expected length " +
            std::to_string(spec.count()) + ", got " + std::to_string(it->second.size()));
    }
    if (it->second.spec() != spec) {
        throw std::invalid_argument("input '" + name + "': expected shape " + spec.describe() +
            ", got " + it->second.spec().describe());
    }
    return it->second;
}

} // namespace minixla::detail
