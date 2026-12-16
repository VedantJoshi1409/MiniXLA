module minixla;
import :graph;
import <cstddef>;
import <map>;
import <memory>;
import <span>;
import <stdexcept>;
import <string>;
import <utility>;
import <vector>;

namespace minixla {
namespace detail {

Specs Input::infer(std::span<const TensorSpec> inputs) const {
    if (!inputs.empty() || name.empty()) {
        throw std::invalid_argument("input needs a name and no operands");
    }
    return {spec};
}

Specs Elementwise::infer(std::span<const TensorSpec> inputs) const {
    if (inputs.size() != 2) throw std::invalid_argument("expected two operands");
    if (inputs[0].rank() == 0) return {inputs[1]};
    if (inputs[1].rank() == 0 || inputs[0] == inputs[1]) return {inputs[0]};
    throw std::invalid_argument("elementwise operands must match or be scalar");
}

Specs MatMul::infer(std::span<const TensorSpec> inputs) const {
    if (inputs.size() != 2 || inputs[0].rank() != 2 || inputs[1].rank() != 2)
        throw std::invalid_argument("matmul needs two matrices");
    if (inputs[0].extent(1) != inputs[1].extent(0))
        throw std::invalid_argument("matmul inner dimensions differ");
    return {TensorSpec{inputs[0].extent(0), inputs[1].extent(1)}};
}

Specs TopK::infer(std::span<const TensorSpec> inputs) const {
    if (inputs.size() != 1 || inputs[0].rank() != 2)
        throw std::invalid_argument("topk needs a matrix");
    const auto columns = inputs[0].extent(1);
    if (!k || k > columns) throw std::invalid_argument("topk needs 1 <= k <= columns");
    if (columns > maxColumns)
        throw std::invalid_argument("topk column index exceeds exact float range");
    const TensorSpec shape{inputs[0].extent(0), k};
    return {shape, shape};
}

Specs GraphData::operandSpecs(const Node& node, std::size_t limit) const {
    Specs specs;
    for (auto id : node.operands) {
        if (id.producer >= nodes.size() || id.resultIndex >= nodes[id.producer].results.size())
            throw std::invalid_argument("missing dependency at node " + std::to_string(limit));
        if (id.producer >= limit)
            throw std::invalid_argument("cycle or forward dependency at node " + std::to_string(limit));
        specs.push_back(nodes[id.producer].results[id.resultIndex]);
    }
    return specs;
}

ValueId GraphData::append(std::unique_ptr<Operation> op, std::vector<ValueId> operands) {
    Node node{std::move(op), std::move(operands), {}};
    // infer first so a bad shape leaves the builder usable
    node.results = node.operation->infer(operandSpecs(node, nodes.size()));
    nodes.push_back(std::move(node));
    return {nodes.size() - 1};
}

} // namespace detail

Graph::Graph(std::unique_ptr<detail::GraphData> graph) : data{std::move(graph)} {}
Graph::~Graph() = default;
Graph::Graph(Graph&&) noexcept = default;
Graph& Graph::operator=(Graph&&) noexcept = default;

GraphBuilder::GraphBuilder()
    : data{std::make_unique<detail::GraphData>()}, key{std::make_shared<detail::GraphKey>()} {}
GraphBuilder::~GraphBuilder() = default;

detail::ValueId GraphBuilder::resolve(const Value& value) const {
    if (value.key != key) {
        throw std::invalid_argument("value belongs to a different graph");
    }
    return value.id;
}

Value GraphBuilder::input(std::string name, TensorSpec spec) {
    const auto [it, inserted] = inputNames.insert(name);
    if (!inserted) throw std::invalid_argument("duplicate input '" + name + "'");
    try {
        auto op = std::make_unique<detail::Input>(std::move(name), spec);
        return {key, data->append(std::move(op), {})};
    } catch (...) {
        // release the name if construction failed
        inputNames.erase(it);
        throw;
    }
}

Value GraphBuilder::constant(const Tensor& dataValue) {
    // moving the storage would let existing element references modify the graph
    return {key, data->append(std::make_unique<detail::Constant>(dataValue), {})};
}

Value GraphBuilder::add(const Value& x, const Value& y) {
    return {key, data->append(std::make_unique<detail::Add>(), {resolve(x), resolve(y)})};
}

Value GraphBuilder::multiply(const Value& x, const Value& y) {
    return {key, data->append(std::make_unique<detail::Multiply>(), {resolve(x), resolve(y)})};
}

Value GraphBuilder::matmul(const Value& x, const Value& y) {
    return {key, data->append(std::make_unique<detail::MatMul>(), {resolve(x), resolve(y)})};
}

TopKResult GraphBuilder::topK(const Value& matrix, std::size_t k) {
    auto first = data->append(std::make_unique<detail::TopK>(k), {resolve(matrix)});
    return {{key, first}, {key, {first.producer, 1}}};
}

Graph GraphBuilder::build(const NamedValues& outputs) {
    if (outputs.empty()) throw std::invalid_argument("graph needs an output");
    std::map<std::string, detail::ValueId> names;
    for (const auto& [name, value] : outputs) {
        if (name.empty()) throw std::invalid_argument("empty output name");
        names.emplace(name, resolve(value));
    }
    // hand off the nodes and start fresh. old handles keep their old key
    GraphBuilder next;
    data->outputs = std::move(names);
    data.swap(next.data);
    key.swap(next.key);
    inputNames.clear();
    return Graph{std::move(next.data)};
}

void GraphVerifier::verify(const Graph& graph) const {
    if (!graph.data) {
        throw std::invalid_argument("graph needs an output");
    }
    graph.data->verify();
}

void detail::GraphData::verify() const {
    if (outputs.empty()) throw std::invalid_argument("graph needs an output");
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const auto& node = nodes[i];
        if (!node.operation || node.operation->infer(operandSpecs(node, i)) != node.results) {
            throw std::invalid_argument("invalid node result shape");
        }
    }
    for (const auto& [name, id] : outputs) {
        if (id.producer >= nodes.size() ||
            id.resultIndex >= nodes[id.producer].results.size()) {
            throw std::invalid_argument("invalid output '" + name + "'");
        }
    }
}

} // namespace minixla
