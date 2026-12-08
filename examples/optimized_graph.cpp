#include <minixla/minixla.hpp>
#include <exception>
#include <iostream>

using namespace minixla;

namespace {
Graph exampleGraph() {
    GraphBuilder b;
    auto x = b.input("x", {3});
    auto two = b.constant(Tensor({}, {2}));
    auto three = b.constant(Tensor({}, {3}));
    auto five = b.constant(Tensor({}, {5}));
    auto foldedFive = b.add(two, three);
    auto first = b.add(x, foldedFive);
    auto second = b.add(x, five);
    auto square = b.multiply(first, second);
    b.multiply(x, x); // unused branch for dce
    return b.build({{"first", first}, {"second", second}, {"square", square}});
}

void print(const char* label, const Results& outputs) {
    std::cout << label;
    for (const auto& [name, tensor] : outputs) {
        std::cout << "  " << name << "=[";
        for (std::size_t i = 0; i < tensor.size(); ++i) {
            if (i) std::cout << ", ";
            std::cout << tensor[i];
        }
        std::cout << ']';
    }
    std::cout << '\n';
}
} // namespace

int main() try {
    auto graph = exampleGraph();
    const Bindings inputs{{"x", {1, 2, 3}}};
    const Results expected{{"first", {6, 7, 8}}, {"second", {6, 7, 8}}, {"square", {36, 49, 64}}};
    auto reference = ReferenceInterpreter{}.evaluate(graph, inputs);
    Compiler compiler;
    auto baseline = compiler.compile(graph, {false, false, false}).run(inputs);
    CompilationReport report;
    auto optimized = compiler.compile(graph, {}, report).run(inputs);
    std::cout << report.format();
    print("Expected ", expected);
    print("Reference", reference);
    print("Baseline ", baseline.outputs);
    print("Optimized", optimized.outputs);
    std::cout << "Executed stores: " << baseline.counters.stores << " -> "
              << optimized.counters.stores << '\n';
    bool passed = reference == expected && baseline.outputs == expected && optimized.outputs == expected;
    std::cout << (passed ? "PASS\n" : "FAIL\n");
    return passed ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
