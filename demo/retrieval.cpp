module demo;
import minixla;
import examples;
import <algorithm>;
import <cstddef>;
import <stdexcept>;
import <string>;
import <utility>;

namespace demo {
using namespace minixla;
namespace {

Example scale(std::size_t columns) {
    GraphBuilder b;
    auto queries = b.input("queries", {2, 2});
    auto candidates = b.input("candidates", {2, columns});
    auto [scores, indices] = b.topK(b.matmul(queries, candidates), 2);
    auto data = Tensor::zeros({2, columns});
    data[0] = 4;
    data[columns + 1] = 5;
    Fixture run{{{"queries", Tensor({2, 2}, {1, 0, 0, 1})}, {"candidates", std::move(data)}},
                {{"scores", Tensor({2, 2}, {4, 0, 5, 0})}, {"indices", Tensor({2, 2}, {0, 1, 1, 0})}}};
    return {b.build({{"scores", scores}, {"indices", indices}}), {std::move(run)}};
}

void independentResults(Check& check) {
    for (bool scoresOnly : {true, false}) {
        auto example = examples::retrieval();
        GraphBuilder b;
        auto queries = b.input("queries", {2, 2});
        auto candidates = b.input("candidates", {2, 5});
        auto [scores, indices] = b.topK(b.matmul(queries, candidates), 2);
        example.graph = scoresOnly ? b.build({{"scores", scores}}) : b.build({{"indices", indices}});
        for (auto& run : example.runs) run.expected.erase(scoresOnly ? "indices" : "scores");
        check.run(example, {});
    }

    // keep the k=1 branch live and the k=3 branch dead, as in the ranking test
    GraphBuilder b;
    auto x = b.input("x", {2, 4});
    auto first = b.topK(x, 2), second = b.topK(x, 2), best = b.topK(x, 1);
    b.topK(x, 3);
    auto sum = b.add(first.indices, second.scores);
    auto graph = b.build({{"a", first.indices}, {"alias", second.indices}, {"s", first.scores},
                          {"best", best.indices}, {"sum", sum}, {"twice", b.add(sum, second.indices)}});
    const Tensor ids({2, 2}, {1, 2, 2, 0});
    Fixture run{{{"x", Tensor({2, 4}, {-3, -1, -1, -4, 4, 4, 9, 4})}},
                {{"a", ids}, {"alias", ids}, {"s", Tensor({2, 2}, {-1, -1, 9, 4})},
                 {"best", Tensor({2, 1}, {1, 2})}, {"sum", Tensor({2, 2}, {0, 1, 11, 4})},
                 {"twice", Tensor({2, 2}, {1, 3, 13, 4})}}};
    auto result = check.run({std::move(graph), {run}}, {});
    check.expect("1 merged", std::to_string(result.report.passes.at(1).changed) + " merged");
    check.expect("1 removed", std::to_string(result.report.passes.at(2).changed) + " removed");
    const auto& ir = result.report.passes.at(2).graphIR;
    check.contains(ir, "%1, %1.1 = topk k=2");
    check.contains(ir, "add %1.1 %1");
    check.contains(ir, "output \"alias\" = %1.1");
}

void measure(Check& check, CompileOptions options) {
    std::size_t locals = 0;
    for (std::size_t columns : {64, 512, 4096}) {
        auto example = scale(columns);
        options.fuseMatmulTopK = false;
        check.note(std::to_string(columns) + " candidates, block " + std::to_string(options.blockSize));
        auto ordinary = check.run(example, options, false);
        options.fuseMatmulTopK = true;
        auto fused = check.run(example, options, false);
        const auto a = ordinary.memory, b = fused.memory;
        check.note("ordinary " + a.format());
        check.note("fused    " + b.format());
        if (!locals) locals = b.localBytes;
        if (ordinary.report.fusedTopK || fused.report.fusedTopK != 1 ||
            a.temporaryBytes != 2 * columns * sizeof(float) ||
            b.temporaryBytes != std::min(columns, options.blockSize) * sizeof(float) ||
            b.localBytes != locals)
            throw std::runtime_error("unexpected scoring storage");
    }
}

} // namespace

void retrieval(int n, Check& check, const Options& options) {
    auto passes = options.passes;
    if (n == 50) return measure(check, passes);
    passes.fuseMatmulTopK = options.fusion.value_or(n != 48);
    auto result = check.run(examples::retrieval(n == 51), passes);
    const bool fused = passes.fuseMatmulTopK && n != 51;
    const auto& report = result.report;
    check.expect(fused ? "1 fused" : "0 fused", std::to_string(report.fusedTopK) + " fused");
    check.contains(report.loweredIR, "compare_swap");
    if (fused) check.contains(report.loweredIR, "in block");
    if (n == 48 && check.recording()) independentResults(check);
    if (n == 49 && !options.ir) check.note(report.loweredIR);
}

} // namespace demo
