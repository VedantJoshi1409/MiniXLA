import minixla;
import examples;
import <exception>;
import <iostream>;

using namespace minixla;

int main() try {
    auto example = examples::branched();
    const auto& graph = example.graph;
    const auto& [inputs, expected] = example.runs.front();
    auto reference = ReferenceInterpreter{}.evaluate(graph, inputs);
    Compiler compiler;
    auto baseline = compiler.compile(graph, {false, false, false}).run(inputs);
    CompilationReport report;
    auto optimized = compiler.compile(graph, {}, report).run(inputs);
    std::cout << report.format();
    std::cout << "Expected   " << examples::describe(expected)
              << "\nReference  " << examples::describe(reference)
              << "\nBaseline   " << examples::describe(baseline.outputs)
              << "\nOptimized  " << examples::describe(optimized.outputs) << '\n';
    std::cout << "Executed stores: " << baseline.counters.stores << " -> "
              << optimized.counters.stores << '\n';
    bool passed = reference == expected && baseline.outputs == expected && optimized.outputs == expected;
    std::cout << (passed ? "PASS\n" : "FAIL\n");
    return passed ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
