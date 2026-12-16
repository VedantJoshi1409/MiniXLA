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
    if (n == 49 && !options.ir) check.note(report.loweredIR);
}

} // namespace demo
