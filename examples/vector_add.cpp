import minixla;
import <cstddef>;
import <exception>;
import <iostream>;

namespace {

void printVector(const char* label, const minixla::Tensor& values) {
    std::cout << label << " [";
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ", ";
        std::cout << values[i];
    }
    std::cout << "]\n";
}

} // namespace

int main() try {
    minixla::GraphBuilder builder;
    const auto x = builder.input("x", {3});
    const auto y = builder.input("y", {3});
    const auto sum = builder.add(x, y);
    const auto graph = builder.build({{"sum", sum}});
    minixla::GraphVerifier{}.verify(graph);

    const minixla::Bindings inputs{{"x", {1, 2, 3}}, {"y", {4, 5, 6}}};
    const minixla::Tensor expected{5, 7, 9};
    const auto reference = minixla::ReferenceInterpreter{}.evaluate(graph, inputs);
    const auto program = minixla::Compiler{}.compile(graph);
    const auto actual = program.run(inputs);

    printVector("Expected: ", expected);
    printVector("Reference:", reference.at("sum"));
    printVector("Lowered:  ", actual.outputs.at("sum"));

    // these small integers are exact floats, so direct comparison works
    const bool passed = reference.at("sum") == expected && actual.outputs.at("sum") == expected;
    std::cout << (passed ? "PASS\n" : "FAIL\n");
    return passed ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << "vector addition failed: " << error.what() << '\n';
    return 1;
}
