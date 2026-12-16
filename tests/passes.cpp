import minixla;
import <bit>;
import <cstddef>;
import <cstdint>;
import <iostream>;
import <stdexcept>;
import <string>;
import <vector>;

using namespace minixla;

namespace {
constexpr CompileOptions baseline{false, false, false};
constexpr CompileOptions folding{true, false, false};
constexpr CompileOptions cse{false, true, false};
constexpr CompileOptions dce{false, false, true};

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

Program isolated(const Graph& graph, CompileOptions options, const std::string& name,
                 std::size_t changed) {
    CompilationReport report;
    auto program = Compiler{}.compile(graph, options, report);
    require(report.passes.size() == 1 && report.passes[0].name == name, "wrong pass selection");
    require(report.passes[0].changed == changed, "wrong transformation count");
    return program;
}

void cascadingFolds() {
    GraphBuilder b;
    auto a = b.constant(Tensor({2, 3}, {1, 2, 3, 4, 5, 6}));
    auto w = b.constant(Tensor({3, 1}, {1, 2, 3}));
    auto s = b.constant(Tensor({}, {2}));
    auto dot = b.matmul(a, w);
    auto sum = b.add(s, dot);
    auto scaled = b.multiply(sum, s);
    auto g = b.build({{"dot", dot}, {"scaled", scaled}});
    Results expected{{"dot", Tensor({2, 1}, {14, 32})}, {"scaled", Tensor({2, 1}, {32, 68})}};
    auto result = isolated(g, folding, "Constant folding", 3).run({});
    require(result.outputs == expected && result.counters.loads == 0, "incomplete cascade");
    require(Compiler{}.compile(g, baseline).run({}).outputs == expected, "baseline matmul");
    require(ReferenceInterpreter{}.evaluate(g, {}) == expected, "original graph changed");
}

void commonExpressions() {
    GraphBuilder b;
    auto x = b.input("x", {2}), y = b.input("y", {2});
    auto a = b.add(x, y), duplicate = b.add(x, y);
    auto p = b.multiply(a, y), q = b.multiply(duplicate, y);
    auto other = b.multiply(a, x);
    auto reversed = b.add(y, x);
    auto g = b.build({{"a", a}, {"alias", duplicate}, {"p", p}, {"q", q},
                      {"other", other}, {"reversed", reversed}, {"shared", b.add(q, p)}});
    Bindings inputs{{"x", {1, 2}}, {"y", {3, 4}}};
    Results expected{{"a", {4, 6}}, {"alias", {4, 6}}, {"p", {12, 24}}, {"q", {12, 24}},
                     {"other", {4, 12}}, {"reversed", {4, 6}}, {"shared", {24, 48}}};
    auto result = isolated(g, cse, "CSE", 2).run(inputs);
    require(result.outputs == expected && result.counters.stores == 10, "incorrect cse remap");
}

void composition() {
    GraphBuilder b;
    auto x = b.input("x", {2}), a = b.constant(Tensor({}, {2}));
    auto four = b.constant(Tensor({}, {4}));
    auto left = b.multiply(x, b.add(a, a)), right = b.multiply(x, four);
    b.multiply(x, x);
    auto g = b.build({{"left", left}, {"right", right}, {"both", b.add(left, right)}});
    CompilationReport report;
    const Bindings values{{"x", {1, 3}}};
    auto optimized = Compiler{}.compile(g, {}, report).run(values);
    auto defaults = Compiler{}.compile(g).run(values);
    require(report.passes.size() == 3 && report.passes[0].changed == 1 &&
            report.passes[1].changed == 2 && report.passes[2].changed == 2, "pass interaction");
    require(defaults.counters.stores == 4 && defaults.outputs == optimized.outputs,
            "single-argument compile must optimize");
    require(optimized.outputs == Results{{"left", {4, 12}}, {"right", {4, 12}}, {"both", {8, 24}}},
            "composed passes changed output aliases");
}

void exactConstants() {
    GraphBuilder b;
    auto scalar = [&](std::uint32_t bits) {
        return b.constant(Tensor({}, {std::bit_cast<float>(bits)}));
    };
    auto g = b.build({{"z", scalar(0)}, {"neg", scalar(0x80000000)},
        {"nan", scalar(0x7fc00011)}, {"alias", scalar(0x7fc00011)}, {"other", scalar(0x7fc00022)},
        {"vector", b.constant(Tensor{0})}, {"matrix", b.constant(Tensor({1, 1}, {0}))}});
    auto result = isolated(g, cse, "CSE", 1).run({}).outputs;
    auto bits = [&](const char* name) { return std::bit_cast<std::uint32_t>(result.at(name)[0]); };
    require(bits("neg") == 0x80000000 && bits("z") == 0, "signed zero merged");
    require(bits("nan") == 0x7fc00011 && bits("alias") == bits("nan") &&
            bits("other") == 0x7fc00022, "nan payload changed");
    require(result.at("matrix").spec().rank() == 2 && result.at("vector").spec().rank() == 1,
            "different constant shapes merged");
}

void deadBranches() {
    GraphBuilder b;
    auto x = b.input("x", {2}), unused = b.input("unused", {2});
    auto kept = b.add(x, x), dead = b.multiply(unused, unused);
    b.add(dead, dead);
    auto g = b.build({{"kept", kept}, {"alias", kept}, {"also", b.multiply(x, kept)}});
    const Bindings inputs{{"x", {2, 3}}, {"unused", {5, 7}}};
    const Results expected{{"kept", {4, 6}}, {"alias", {4, 6}}, {"also", {8, 18}}};
    auto result = isolated(g, dce, "DCE", 2).run(inputs);
    require(result.outputs == expected && result.counters.stores == 4, "incorrect dce roots");

    for (int mask = 0; mask < 8; ++mask) {
        CompileOptions options{bool(mask & 1), bool(mask & 2), bool(mask & 4)};
        CompilationReport report;
        auto program = Compiler{}.compile(g, options, report);
        require(program.run(inputs).outputs == expected, "pass combination changed outputs");
        std::vector<std::string> names;
        for (const auto& pass : report.passes) names.push_back(pass.name);
        std::vector<std::string> selected;
        if (options.constantFolding) selected.push_back("Constant folding");
        if (options.cse) selected.push_back("CSE");
        if (options.deadCodeElimination) selected.push_back("DCE");
        require(names == selected, "pass order changed");
        try { program.run({{"x", {2, 3}}}); }
        catch (const std::invalid_argument& e) {
            require(std::string(e.what()) == "missing input 'unused'", "unused input diagnostic");
            continue;
        }
        throw std::runtime_error("unused input binding became optional");
    }
}
} // namespace

int main() {
    cascadingFolds();
    commonExpressions();
    composition();
    exactConstants();
    deadBranches();
    std::cout << "Optimization checks passed (all 8 configurations)\n";
}
