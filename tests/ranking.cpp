#include <minixla/minixla.hpp>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace minixla;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void rejects(auto action) {
    try { action(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("accepted invalid topk");
}

void validation() {
    GraphBuilder b, other;
    auto x = b.input("x", {2, 3});
    rejects([&] { b.topK(b.input("scalar", {}), 1); });
    rejects([&] { b.topK(b.input("vector", {4}), 1); });
    rejects([&] { b.topK(b.input("empty", {2, 0}), 1); });
    rejects([&] { b.topK(x, 0); });
    rejects([&] { b.topK(x, 4); });
    rejects([&] { other.topK(x, 1); });
    rejects([&] { b.topK(b.input("wide", {1, 16777218}), 1); });
    b.topK(b.input("limit", {1, 16777217}), 1);
    auto [scores, indices] = b.topK(x, 1);
    GraphVerifier{}.verify(b.build({{"s", scores}, {"i", indices}}));
    rejects([&] { b.topK(indices, 1); });
}

void rewrites(bool constant) {
    GraphBuilder b;
    const Tensor data({2, 4}, {-3, -1, -1, -4, 4, 4, 9, 4});
    auto x = constant ? b.constant(data) : b.input("x", data.spec());
    auto first = b.topK(x, 2), second = b.topK(x, 2), best = b.topK(x, 1);
    b.topK(x, 3);
    auto sum = b.add(first.indices, second.scores);
    auto graph = b.build({{"a", first.indices}, {"alias", second.indices}, {"s", first.scores},
                          {"best", best.indices}, {"sum", sum}, {"twice", b.add(sum, second.indices)}});
    const Tensor indices({2, 2}, {1, 2, 2, 0});
    const Results expected{{"a", indices}, {"alias", indices}, {"s", Tensor({2, 2}, {-1, -1, 9, 4})},
        {"best", Tensor({2, 1}, {1, 2})}, {"sum", Tensor({2, 2}, {0, 1, 11, 4})},
        {"twice", Tensor({2, 2}, {1, 3, 13, 4})}};
    Bindings inputs;
    if (!constant) inputs.emplace("x", data);
    require(ReferenceInterpreter{}.evaluate(graph, inputs) == expected, "reference ranking");
    for (int mask = 0; mask < 8; ++mask) {
        CompileOptions options{bool(mask & 1), bool(mask & 2), bool(mask & 4), true};
        CompilationReport report;
        auto program = Compiler{}.compile(graph, options, report);
        auto run = program.run(inputs);
        require(run.outputs == expected, "lost result slot or alias");
        if (constant && options.constantFolding)
            require(run.counters.loads == 0 && report.passes[0].changed == 6, "partial fold");
        if (!constant && mask == 7) {
            require(report.passes[1].changed == 1 && report.passes[2].changed == 1, "topk cse/dce");
            require(report.passes[2].graphIR.find("%1, %1.1 = topk k=2") != std::string::npos &&
                    report.passes[2].graphIR.find("add %1.1 %1") != std::string::npos, "result ids");
            require(report.loweredIR.find("compare_swap") != std::string::npos, "missing selection");
        }
    }
}

void ordering() {
    GraphBuilder b;
    auto [scores, indices] = b.topK(b.input("x", {1, 8}), 8);
    auto graph = b.build({{"s", scores}, {"i", indices}});
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const auto inf = std::numeric_limits<float>::infinity();
    Bindings inputs{{"x", Tensor({1, 8}, {nan, -0.f, -inf, 0.f, nan, inf, -2, inf})}};
    auto verify = [](const Results& out) {
        require(out.at("i") == Tensor({1, 8}, {5, 7, 1, 3, 6, 2, 0, 4}), "non-finite order");
        const auto& s = out.at("s");
        require(s[2] == 0 && std::signbit(s[2]) && s[3] == 0 && !std::signbit(s[3]) &&
                std::isnan(s[6]) && std::isnan(s[7]), "lost zero sign or NaN");
    };
    verify(ReferenceInterpreter{}.evaluate(graph, inputs));
    verify(Compiler{}.compile(graph).run(inputs).outputs);
}
} // namespace

int main() {
    validation();
    rewrites(false);
    rewrites(true);
    ordering();
    std::cout << "TopK checks passed\n";
}
