module minixla;
import :graph;
import <algorithm>;
import <cmath>;
import <cstddef>;
import <numeric>;
import <utility>;
import <vector>;

namespace minixla {
namespace detail {

Tensors Input::evaluate(const Arguments&, const Bindings& inputs) const {
    return {bindInput(inputs, name, spec)};
}

Tensors Elementwise::evaluate(const Arguments& args, const Bindings&) const {
    const auto& x = args.at(0).get();
    const auto& y = args.at(1).get();
    auto result = Tensor::zeros(x.spec().rank() ? x.spec() : y.spec());
    for (std::size_t i = 0; i < result.size(); ++i) {
        const float a = x[x.spec().rank() ? i : 0];
        const float b = y[y.spec().rank() ? i : 0];
        result[i] = kind == Kind::Add ? a + b : a * b;
    }
    return {std::move(result)};
}

Tensors MatMul::evaluate(const Arguments& args, const Bindings&) const {
    const auto& a = args.at(0).get();
    const auto& b = args.at(1).get();
    const auto rows = a.spec().extent(0), inner = a.spec().extent(1), cols = b.spec().extent(1);
    auto result = Tensor::zeros({rows, cols});
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            float acc = 0;
            for (std::size_t k = 0; k < inner; ++k) acc += a[r * inner + k] * b[k * cols + c];
            result[r * cols + c] = acc;
        }
    }
    return {std::move(result)};
}

Tensors TopK::evaluate(const Arguments& args, const Bindings&) const {
    const auto& matrix = args.at(0).get();
    const auto rows = matrix.spec().extent(0), cols = matrix.spec().extent(1);
    auto scores = Tensor::zeros({rows, k}), indices = Tensor::zeros({rows, k});
    std::vector<std::size_t> order(cols);
    for (std::size_t r = 0; r < rows; ++r) {
        std::iota(order.begin(), order.end(), std::size_t{0});
        // stable sorting starts with columns in tie-break order
        std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) {
            const float x = matrix[r * cols + i], y = matrix[r * cols + j];
            return !std::isnan(x) && (std::isnan(y) || x > y);
        });
        for (std::size_t rank = 0; rank < k; ++rank) {
            scores[r * k + rank] = matrix[r * cols + order[rank]];
            indices[r * k + rank] = static_cast<float>(order[rank]);
        }
    }
    return {std::move(scores), std::move(indices)};
}

} // namespace detail

Results ReferenceInterpreter::evaluate(const Graph& graph, const Bindings& inputs) const {
    GraphVerifier{}.verify(graph);
    // cache each result once, even when both operands share a producer
    std::vector<detail::Tensors> values;
    for (const auto& node : graph.data->nodes) {
        detail::Arguments args;
        for (auto id : node.operands) {
            args.emplace_back(values.at(id.producer).at(id.resultIndex));
        }
        values.push_back(node.operation->evaluate(args, inputs));
    }

    Results outputs;
    for (const auto& [name, id] : graph.data->outputs) {
        outputs.emplace(name, values.at(id.producer).at(id.resultIndex));
    }
    return outputs;
}

} // namespace minixla
