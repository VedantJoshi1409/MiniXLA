module minixla.tensor;
import <algorithm>;
import <cstddef>;
import <initializer_list>;
import <limits>;
import <stdexcept>;
import <string>;
import <utility>;
import <vector>;

namespace minixla {

TensorSpec::TensorSpec(std::initializer_list<std::size_t> extents) : dimensions{extents.size()} {
    if (rank() > 2) throw std::invalid_argument("only rank zero, one and two are supported");
    std::copy(extents.begin(), extents.end(), dims.begin());
    if (rank() == 2 && dims[0] && dims[1] > std::numeric_limits<std::size_t>::max() / dims[0]) {
        throw std::invalid_argument("tensor shape exceeds addressable size");
    }
}

std::size_t TensorSpec::extent(std::size_t axis) const {
    if (axis >= rank()) throw std::out_of_range("invalid tensor axis");
    return dims[axis];
}

std::size_t TensorSpec::count() const {
    if (rank() == 0) return 1;
    return rank() == 1 ? dims[0] : dims[0] * dims[1];
}

std::string TensorSpec::describe() const {
    if (rank() == 0) return "scalar";
    auto text = "[" + std::to_string(dims[0]);
    if (rank() == 2) text += "," + std::to_string(dims[1]);
    return text + "]";
}

Tensor::Tensor(std::initializer_list<float> values) : shape{values.size()}, data{values} {}

Tensor::Tensor(TensorSpec spec, std::vector<float> values) : shape{spec}, data{std::move(values)} {
    if (data.size() != spec.count()) throw std::invalid_argument("data size differs from shape " + spec.describe());
}

Tensor::Tensor(Tensor&& other) noexcept : shape{other.shape} {
    data.swap(other.data);
    other.shape = TensorSpec{0}; // moved-from tensors are empty vectors
}

Tensor& Tensor::operator=(Tensor other) noexcept {
    // commit shape and data together after the copy succeeds
    std::swap(shape, other.shape);
    data.swap(other.data);
    return *this;
}

Tensor Tensor::zeros(TensorSpec spec) {
    return {spec, std::vector<float>(spec.count())};
}

} // namespace minixla
