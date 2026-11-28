#include <minixla/minixla.hpp>

int main() {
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
    return reference.at("sum") == expected ? 0 : 1;
}
