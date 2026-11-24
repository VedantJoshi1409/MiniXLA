#include <minixla/minixla.hpp>

int main() {
    minixla::GraphBuilder builder;
    const auto x = builder.input("x", {3});
    const auto y = builder.input("y", {3});
    const auto sum = builder.add(x, y);
    const auto graph = builder.build({{"sum", sum}});
    minixla::GraphVerifier{}.verify(graph);
}
