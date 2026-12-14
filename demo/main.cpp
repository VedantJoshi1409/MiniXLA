#include "check.hpp"
#include <minixla/llvm.hpp>
#include <charconv>
#include <fstream>
#include <string_view>

namespace demo {

Observation Check::run(const Example& example, CompileOptions passes) {
    Observation result;
    passes.captureIR = true;
    auto& report = result.report;
    const auto program = Compiler{}.compile(example.graph, passes, report);
    if (!options.llvm.empty()) {
        std::ofstream file{options.llvm};
        file << emitLLVM(program).ir;
        file.close();
        if (!file) throw std::runtime_error("cannot write " + options.llvm);
    }
    if (options.ir) {
        details << "\nOriginal\n" << report.originalIR;
        for (const auto& pass : report.passes)
            details << "After " << pass.name << '\n' << pass.graphIR;
        details << "Lowered\n" << report.loweredIR;
    }
    if (options.reports)
        details << '\n' << (report.passes.empty() ? "No passes\n" : report.format());

    for (const auto& fixture : example.runs) {
        if (!fixture.inputs.empty() && (example.runs.size() > 1 || options.number))
            details << (options.number ? "\n  " : " | ") << examples::describe(fixture.inputs);
        auto actual = program.run(fixture.inputs);
        auto reference = ReferenceInterpreter{}.evaluate(example.graph, fixture.inputs);
        result.counters = actual.counters;
        const auto expected = examples::describe(fixture.expected);
        expect(expected, examples::describe(actual.outputs));
        if (options.compare || reference != actual.outputs)
            details << " | reference " << examples::describe(reference);
        if (options.counters) details << " | " << actual.counters.format();
        // compare names and shapes too, even if the flattened values look alike
        if (actual.outputs != fixture.expected || reference != actual.outputs) {
            details << " | output name, shape or value mismatch";
            passed = false;
        }
    }
    return result;
}

bool Check::show(int number, const std::string& title) const {
    std::cout << number << (passed ? " PASS " : " FAIL ") << title << details.str() << '\n';
    return passed;
}

namespace {
constexpr std::string_view titles[] = {
    "Public vector-add client", "Tensor graph", "Constants and sizes", "Elementwise shapes",
    "Shape mismatch", "Rectangular shapes and invalid matmul", "Malformed dependencies",
    "Named bindings", "Addition by rank", "Multiplication by rank", "Broadcast both ways",
    "Rectangular product", "Shared result", "Multiple outputs",
    "Buffer and loop IR", "Constant and output buffers", "Indexed loads and stores", "Out of bounds",
    "Half-open loop", "Nested indices", "Row-major offsets", "Scalar arithmetic",
    "Dot product reset", "Vector-add counters",
    "Buffer bindings", "Lowered constants", "Addition loop", "Multiplication loop",
    "Broadcast indexing", "Matmul lowering", "Shared schedule",
    "Unused operation", "Dead chain", "All output roots", "Identical expressions",
    "Shared CSE replacement", "Distinct expressions", "Scalar fold", "Tensor fold",
    "Cascading folds", "Pass interaction",
    "Vector arithmetic", "Matrix with bias", "Branched graph", "Two-layer network",
    "Pass selection", "Program reuse"
};
static_assert(std::size(titles) == 47);

void usage() {
    std::cout << "usage: build/demo [--check 1..47] [--ir] [--reports] [--counters] [--compare]\n"
              << "                  [--no-fold] [--no-cse] [--no-dce] [--llvm FILE.ll]\n"
              << "Pass switches configure checks 42-47. Earlier checks isolate fixed pipelines.\n";
}

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg{argv[i]};
        if (arg == "--check" && i + 1 < argc) {
            std::string_view number{argv[++i]};
            auto end = number.data() + number.size();
            auto [p, error] = std::from_chars(number.data(), end, options.number);
            if (error != std::errc{} || p != end || options.number < 1 || options.number > 47)
                throw std::invalid_argument("expected a check number from 1 through 47");
        } else if (arg == "--llvm" && i + 1 < argc) {
            options.llvm = argv[++i];
            if (!options.llvm.ends_with(".ll")) throw std::invalid_argument("expected a .ll file");
        } else if (arg == "--no-fold") options.passes.constantFolding = false;
        else if (arg == "--no-cse") options.passes.cse = false;
        else if (arg == "--no-dce") options.passes.deadCodeElimination = false;
        else if (arg == "--ir") options.ir = true;
        else if (arg == "--reports") options.reports = true;
        else if (arg == "--counters") options.counters = true;
        else if (arg == "--compare") options.compare = true;
        else throw std::invalid_argument("unknown or incomplete option " + std::string(arg));
    }
    if (!options.llvm.empty() && (!options.number || options.number == 5 || options.number == 6 ||
                                  options.number == 7 || options.number == 18))
        throw std::invalid_argument("--llvm needs one executable --check");
    if (options.number && (options.number == 30 || options.number == 36 || options.number == 41))
        options.ir = true;
    return options;
}

int run(const Options& options) {
    int passed = 0, total = 0;
    for (int n = 1; n <= 47; ++n) {
        if (options.number && n != options.number) continue;
        if (!options.number) {
            switch (n) {
            case 1: std::cout << "Client, graph and verification\n"; break;
            case 8: std::cout << "\nReference execution\n"; break;
            case 15: std::cout << "\nLowered execution\n"; break;
            case 25: std::cout << "\nCompilation\n"; break;
            case 32: std::cout << "\nOptimization\n"; break;
            case 42: std::cout << "\nExamples and reuse\n"; break;
            }
        }
        ++total;
        Check check{options};
        std::string title{titles[n - 1]};
        try {
            if (n <= 31) core(n, check);
            else if (n <= 41) optimization(n, check);
            else clients(n, check, options.passes);
            if (check.show(n, title)) ++passed;
        } catch (const std::exception& error) {
            std::cerr << n << " FAIL " << title << " | " << error.what() << '\n';
        }
    }
    std::cout << passed << '/' << total << " checks passed\n";
    return passed == total ? 0 : 1;
}
} // namespace
} // namespace demo

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view{argv[1]} == "--help") {
        demo::usage();
        return 0;
    }
    return demo::run(demo::parse(argc, argv));
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    demo::usage();
    return 2;
}
