#include "bindings.hpp"
#include "graph.hpp"

namespace minixla {
namespace detail {

Tensors Input::evaluate(const Arguments&, const Bindings& inputs) const {
    return {bindInput(inputs, name, spec)};
}

Tensors Add::evaluate(const Arguments& args, const Bindings&) const {
    const auto& x = args.at(0).get();
    const auto& y = args.at(1).get();
    Tensor sum = Tensor::zeros(x.spec());
    // graph verification and binding already checked both lengths
    for (std::size_t i = 0; i < x.size(); ++i) {
        sum[i] = x[i] + y[i];
    }
    Tensors results;
    results.push_back(std::move(sum));
    return results;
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
