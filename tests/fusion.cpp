import minixla;
import minixla.llvm;
import <cstddef>;
import <iostream>;
import <stdexcept>;

using namespace minixla;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

constexpr CompileOptions fused{.fuseMatmulTopK = true, .blockSize = 3};

void shapes() {
    for (std::size_t cols : {1, 2, 5, 9, 11}) {
        for (std::size_t k = 1; k <= cols; ++k) {
            GraphBuilder b;
            auto x = b.input("x", {2, 2}), y = b.input("y", {2, cols});
            auto [scores, indices] = b.topK(b.matmul(x, y), k);
            auto graph = b.build({{"s", scores}, {"i", indices}});
            for (std::size_t width : {1, 2, 3, 8, 20}) {
                CompilationReport report;
                auto options = fused;
                options.blockSize = width;
                auto program = Compiler{}.compile(graph, options, report);
                require(report.fusedTopK == 1, "missed fusion");
                for (int shift : {1, 4}) {
                    Tensor candidates = Tensor::zeros({2, cols});
                    for (std::size_t i = 0; i < candidates.size(); ++i)
                        candidates[i] = static_cast<int>((i * 3 + shift) % 7) - 4;
                    Bindings inputs{{"x", Tensor({2, 2}, {1, 2, -2, 0})}, {"y", candidates}};
                    auto actual = program.run(inputs);
                    require(actual.outputs == ReferenceInterpreter{}.evaluate(graph, inputs), "ranking");
                    require(actual.counters.multiplications == 4 * cols, "wrong last block length");
                }
            }
        }
    }
}

void uses() {
    const Bindings inputs{{"x", Tensor({1, 1}, {1})}, {"y", Tensor({1, 5}, {2, 4, -1, 4, 9})}};
    for (int mode = 0; mode < 7; ++mode) {
        GraphBuilder b;
        auto x = b.input("x", {1, 1}), y = b.input("y", {1, 5});
        auto matrix = b.matmul(x, y);
        auto [scores, indices] = b.topK(matrix, 2);
        NamedValues outputs{{"ranked", mode == 0 ? scores : indices}};
        if (mode == 2) outputs.emplace("full", matrix);
        if (mode == 3) outputs.emplace("other", b.multiply(matrix, matrix));
        if (mode == 4) outputs.emplace("other", b.topK(matrix, 1).scores);
        if (mode == 5) b.add(matrix, matrix);
        if (mode == 6) {
            auto duplicate = b.topK(b.matmul(x, y), 2);
            outputs.emplace("alias", duplicate.indices);
            outputs.emplace("sum", b.add(duplicate.scores, indices));
        }
        auto graph = b.build(outputs);
        auto expected = ReferenceInterpreter{}.evaluate(graph, inputs);
        for (bool optimize : {true, false}) {
            CompileOptions options = fused;
            options.deadCodeElimination = options.cse = optimize;
            CompilationReport report;
            auto program = Compiler{}.compile(graph, options, report);
            auto count = mode < 2 || (mode == 5 && optimize) ? 1u : 0u;
            if (mode == 6) count = optimize ? 1 : 2;
            require(report.fusedTopK == count, "wrong fusion decision");
            require(program.run(inputs).outputs == expected, "lost observable use");
            if (mode < 2) {
                const auto bytes = program.memory();
                require(bytes.outputBytes == 8 && bytes.temporaryBytes == 8 + 12,
                        "unreturned ranking not counted");
            }
            if (mode == 6 && optimize)
                require(program.memory().resultBytes == 24 && program.memory().outputBytes == 16,
                        "alias storage");
        }
    }
}

Graph retrieval(std::size_t columns) {
    GraphBuilder b;
    auto x = b.input("queries", {2, 3}), y = b.input("candidates", {3, columns});
    auto [scores, indices] = b.topK(b.matmul(x, y), 2);
    return b.build({{"scores", scores}, {"indices", indices}});
}

void memory() {
    std::size_t previous = 0, bounded = 0;
    for (std::size_t cols : {13, 101, 4096}) {
        auto graph = retrieval(cols);
        auto ordinary = Compiler{}.compile(graph);
        auto blocked = Compiler{}.compile(graph, fused);
        auto a = ordinary.memory(), b = blocked.memory();
        for (const auto* program : {&ordinary, &blocked}) {
            auto usage = program->memory();
            std::size_t payload = 0;
            for (const auto& slot : emitLLVM(*program).buffers)
                payload += sizeof(float) * slot.spec.count();
            require(usage.inputBytes == (6 + 3 * cols) * sizeof(float) &&
                    usage.outputBytes == 32 && usage.resultBytes == 32 && usage.localBytes > 0 &&
                    usage.constantBytes == 0 &&
                    payload == usage.inputBytes + usage.outputBytes + usage.temporaryBytes,
                    "memory differs from layout");
        }
        require(a.temporaryBytes == 2 * cols * sizeof(float) && a.scratchBytes() > previous,
                "ordinary matrix allocation");
        require(b.temporaryBytes == 3 * sizeof(float) && (!bounded || b.scratchBytes() == bounded),
                "unbounded scratch");
        previous = a.scratchBytes();
        bounded = b.scratchBytes();
    }
}

void invalidWidths() {
    auto graph = retrieval(5);
    for (auto width : {0, 16777218}) {
        auto options = fused;
        options.blockSize = width;
        try { Compiler{}.compile(graph, options); }
        catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("invalid block size");
    }
}
} // namespace

int main() {
    invalidWidths();
    shapes();
    uses();
    memory();
    std::cout << "Fusion checks passed\n";
}
