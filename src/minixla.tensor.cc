export module minixla.tensor;
export import <array>;
import <compare>;
import <cstddef>;
export import <initializer_list>;
export import <string>;
export import <vector>;

export namespace minixla {

class TensorSpec {
    std::array<std::size_t, 2> dims{};
    std::size_t dimensions = 0;
public:
    TensorSpec(std::initializer_list<std::size_t> extents = {});
    std::size_t rank() const { return dimensions; }
    std::size_t extent(std::size_t axis) const;
    std::size_t count() const;
    std::string describe() const;
    auto operator<=>(const TensorSpec&) const = default;
};

class Tensor {
    TensorSpec shape;
    std::vector<float> data;
public:
    // a plain list still builds a vector, including a one-element vector
    Tensor(std::initializer_list<float> values);
    Tensor(TensorSpec spec, std::vector<float> values);
    Tensor(const Tensor&) = default;
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor other) noexcept;
    static Tensor zeros(TensorSpec spec);
    const TensorSpec& spec() const { return shape; }
    std::size_t size() const { return data.size(); }
    float& operator[](std::size_t i) { return data.at(i); }
    float operator[](std::size_t i) const { return data.at(i); }
    const std::vector<float>& values() const { return data; }
    bool operator==(const Tensor&) const = default;
};

} // namespace minixla
