#include "graph.hpp"
#include "loop.hpp"
#include <bit>
#include <cstdint>
#include <sstream>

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

    void replace(std::size_t old, ValueId first) {
        const auto& specs = result->nodes.at(first.producer).results;
        if (source.nodes[old].results != specs) throw std::logic_error("rewrite changed result shapes");
        for (std::size_t slot = 0; slot < specs.size(); ++slot) {
            values[old].push_back({first.producer, slot});
        }
    }

    void copy(std::size_t old) {
        const auto& node = source.nodes[old];
        replace(old, append(node.operation->clone(), operands(node)));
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
                if (results.size() != 1) throw std::logic_error("expected one arithmetic result");
                auto constant = std::make_unique<Constant>(std::move(results.front()));
                rewrite.replace(i, rewrite.append(std::move(constant), {}));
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
        std::map<ExpressionKey, ValueId> known;
        std::size_t merged = 0;
        for (std::size_t i = 0; i < g.nodes.size(); ++i) {
            const auto& node = g.nodes[i];
            auto kind = node.operation->kindOf();
            if (kind == OpKind::Input) {
                rewrite.copy(i);
                continue;
            }
            ExpressionKey key{kind, node.results, rewrite.operands(node), {}};
            if (const auto* constant = dynamic_cast<const Constant*>(node.operation.get())) {
                for (const auto& value : constant->data.values())
                    key.bits.push_back(std::bit_cast<std::uint32_t>(value));
            }
            if (auto found = known.find(key); found != known.end()) {
                rewrite.replace(i, found->second);
                ++merged;
            } else {
                rewrite.copy(i);
                known.emplace(std::move(key), rewrite.translate({i, 0}));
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
    return out.str();
}

Program Compiler::compile(const Graph& graph, CompileOptions options, CompilationReport& report) const {
    GraphVerifier{}.verify(graph);
    CompilationReport completed;
    if (options.captureIR) completed.originalIR = printGraph(graph);
    auto optimized = detail::PassManager{options}.run(graph, completed);
    Program program{Lowerer{}.lower(optimized ? *optimized : graph)};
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
