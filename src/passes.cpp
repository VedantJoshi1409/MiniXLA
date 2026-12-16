module minixla;
import :graph;
import :loop;
import <bit>;
import <compare>;
import <cstddef>;
import <cstdint>;
import <map>;
import <memory>;
import <optional>;
import <sstream>;
import <stdexcept>;
import <string>;
import <utility>;
import <vector>;

namespace minixla::detail {
namespace {

// all replacements name results in the new graph
class GraphRewriter {
    const GraphData& source;
    std::unique_ptr<GraphData> result = std::make_unique<GraphData>();
    std::vector<std::vector<ValueId>> values;
public:
    explicit GraphRewriter(const GraphData& source) : source{source}, values(source.nodes.size()) {}

    ValueId translate(ValueId id) const { return values.at(id.producer).at(id.resultIndex); }
    std::vector<ValueId> operands(const Node& node) const {
        std::vector<ValueId> args;
        for (auto id : node.operands) args.push_back(translate(id));
        return args;
    }

    const Tensor* literal(ValueId id) const {
        const auto& op = *result->nodes.at(id.producer).operation;
        if (const auto* constant = dynamic_cast<const Constant*>(&op)) return &constant->data;
        return nullptr;
    }

    ValueId append(std::unique_ptr<Operation> op, std::vector<ValueId> args) {
        return result->append(std::move(op), std::move(args));
    }

    void replace(std::size_t old, std::vector<ValueId> replacements) {
        const auto& specs = source.nodes.at(old).results;
        if (replacements.size() != specs.size() || !values.at(old).empty())
            throw std::logic_error("invalid result mapping");
        for (std::size_t slot = 0; slot < specs.size(); ++slot) {
            const auto id = replacements[slot];
            if (result->nodes.at(id.producer).results.at(id.resultIndex) != specs[slot])
                throw std::logic_error("rewrite changed result shape");
        }
        values[old] = std::move(replacements);
    }

    void copy(std::size_t old) {
        const auto& node = source.nodes[old];
        auto first = append(node.operation->clone(), operands(node));
        std::vector<ValueId> copies;
        for (std::size_t slot = 0; slot < node.results.size(); ++slot)
            copies.push_back({first.producer, slot});
        replace(old, std::move(copies));
    }

    void reuse(std::size_t old, std::size_t earlier) {
        replace(old, values.at(earlier));
    }

    std::unique_ptr<GraphData> finish() {
        // output aliases go through exactly the same map as operand uses
        for (const auto& [name, id] : source.outputs) result->outputs.emplace(name, translate(id));
        return std::move(result);
    }
};
} // namespace

class GraphPass {
    virtual std::size_t transform(const GraphData&, GraphRewriter&) const = 0;
    std::string name;
    std::string action;
protected:
    GraphPass(std::string name, std::string action)
        : name{std::move(name)}, action{std::move(action)} {}
public:
    virtual ~GraphPass() = default;
    Graph run(const Graph& graph, CompilationReport& report) const {
        GraphRewriter rewrite{*graph.data};
        auto changed = transform(*graph.data, rewrite);
        Graph next{rewrite.finish()};
        GraphVerifier{}.verify(next);
        report.passes.push_back({name, action, changed, graph.data->nodes.size(), next.data->nodes.size(), {}});
        return next;
    }
};

namespace {
class ConstantFolding final : public GraphPass {
public:
    ConstantFolding() : GraphPass{"Constant folding", "folded"} {}
private:
    std::size_t transform(const GraphData& g, GraphRewriter& rewrite) const override {
        std::size_t folded = 0;
        for (std::size_t i = 0; i < g.nodes.size(); ++i) {
            const auto& node = g.nodes[i];
            Arguments literals;
            for (auto id : rewrite.operands(node)) {
                if (const auto* value = rewrite.literal(id)) literals.emplace_back(*value);
                else break;
            }
            // all current arithmetic ops are pure. leaves have no operands
            if (!literals.empty() && literals.size() == node.operands.size()) {
                auto results = node.operation->evaluate(literals, {});
                std::vector<ValueId> constants;
                for (auto& tensor : results) {
                    auto op = std::make_unique<Constant>(std::move(tensor));
                    constants.push_back(rewrite.append(std::move(op), {}));
                }
                rewrite.replace(i, std::move(constants));
                ++folded;
            } else {
                rewrite.copy(i);
            }
        }
        return folded;
    }
};

struct ExpressionKey {
    OpKind kind;
    Specs results;
    std::vector<ValueId> operands;
    std::vector<std::uint32_t> bits;
    auto operator<=>(const ExpressionKey&) const = default;
};

class CSE final : public GraphPass {
public:
    CSE() : GraphPass{"CSE", "merged"} {}
private:
    std::size_t transform(const GraphData& g, GraphRewriter& rewrite) const override {
        std::map<ExpressionKey, std::size_t> known;
        std::size_t merged = 0;
        for (std::size_t i = 0; i < g.nodes.size(); ++i) {
            const auto& node = g.nodes[i];
            auto kind = node.operation->kindOf();
            if (kind == OpKind::Input) {
                rewrite.copy(i);
                continue;
            }
            // result shapes include k for topk, even when just one result is live
            ExpressionKey key{kind, node.results, rewrite.operands(node), {}};
            if (const auto* constant = dynamic_cast<const Constant*>(node.operation.get())) {
                for (const auto& value : constant->data.values())
                    key.bits.push_back(std::bit_cast<std::uint32_t>(value));
            }
            if (auto found = known.find(key); found != known.end()) {
                rewrite.reuse(i, found->second);
                ++merged;
            } else {
                rewrite.copy(i);
                known.emplace(std::move(key), i);
            }
        }
        return merged;
    }
};

class DeadCodeElimination final : public GraphPass {
public:
    DeadCodeElimination() : GraphPass{"DCE", "removed"} {}
private:
    std::size_t transform(const GraphData& g, GraphRewriter& rewrite) const override {
        std::vector<bool> live(g.nodes.size());
        for (const auto& [name, id] : g.outputs) live[id.producer] = true;
        // producers precede consumers, so a single reverse walk reaches every dependency
        for (std::size_t i = live.size(); i-- > 0;) {
            if (live[i]) for (auto id : g.nodes[i].operands) live[id.producer] = true;
        }
        std::size_t removed = 0;
        for (std::size_t i = 0; i < live.size(); ++i) {
            // keep every declared input in the public binding contract
            if (live[i] || g.nodes[i].operation->kindOf() == OpKind::Input) rewrite.copy(i);
            else ++removed;
        }
        return removed;
    }
};

class PassManager {
    std::vector<std::unique_ptr<GraphPass>> passes;
    bool captureIR;
public:
    explicit PassManager(CompileOptions options) : captureIR{options.captureIR} {
        if (options.constantFolding) passes.push_back(std::make_unique<ConstantFolding>());
        if (options.cse) passes.push_back(std::make_unique<CSE>());
        if (options.deadCodeElimination) passes.push_back(std::make_unique<DeadCodeElimination>());
    }
    std::optional<Graph> run(const Graph& original, CompilationReport& report) const {
        std::optional<Graph> current;
        for (const auto& pass : passes) {
            current = pass->run(current ? *current : original, report);
            if (captureIR) report.passes.back().graphIR = printGraph(*current);
        }
        return current;
    }
};
} // namespace
} // namespace minixla::detail

namespace minixla {

std::string CompilationReport::format() const {
    std::ostringstream out;
    for (const auto& pass : passes) {
        out << pass.name << ": " << pass.changed << " " << pass.action << " (" << pass.nodesBefore
            << " -> " << pass.nodesAfter << " nodes)\n";
    }
    if (topKCount) out << "Matmul + TopK: " << fusedTopK << " of " << topKCount << " fused\n";
    return out.str();
}

Program Compiler::compile(const Graph& graph, CompileOptions options, CompilationReport& report) const {
    GraphVerifier{}.verify(graph);
    if (!options.blockSize || options.blockSize > detail::maxColumns)
        throw std::invalid_argument("block size must be between 1 and 16777217");
    CompilationReport completed;
    if (options.captureIR) completed.originalIR = printGraph(graph);
    auto optimized = detail::PassManager{options}.run(graph, completed);
    Program program{Lowerer{}.lower(optimized ? *optimized : graph, options, completed)};
    if (options.captureIR) completed.loweredIR = printLoopIR(program);
    report = std::move(completed);
    return program;
}

Program Compiler::compile(const Graph& graph, CompileOptions options) const {
    CompilationReport report;
    return compile(graph, options, report);
}

Program Compiler::compile(const Graph& graph) const {
    return compile(graph, {});
}

} // namespace minixla
