import minixla;
import <iostream>;
import <stdexcept>;
import <utility>;

using namespace minixla;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void rejects(auto action) {
    try { action(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid shape accepted");
}

void compare(const Graph& graph, const Bindings& inputs, const Results& expected) {
    check(ReferenceInterpreter{}.evaluate(graph, inputs) == expected, "reference result");
    check(Compiler{}.compile(graph).run(inputs).outputs == expected, "lowered result");
}

void elementwise(Tensor operand, Tensor sums, Tensor products, Tensor squares) {
    GraphBuilder b;
    auto x = b.input("x", operand.spec());
    auto s = b.constant(Tensor({}, {2}));
    auto graph = b.build({{"addL", b.add(s, x)}, {"addR", b.add(x, s)},
        {"mulL", b.multiply(s, x)}, {"mulR", b.multiply(x, s)}, {"square", b.multiply(x, x)}});
    compare(graph, {{"x", operand}}, {{"addL", sums}, {"addR", sums},
        {"mulL", products}, {"mulR", products}, {"square", squares}});
}

void matrices() {
    GraphBuilder b;
    auto a = b.input("a", {2, 3});
    auto w = b.constant(Tensor({3, 2}, {7, 8, 9, 10, 11, 12}));
    auto graph = b.build({{"product", b.matmul(a, w)}, {"double", b.add(a, a)}});
    const Bindings inputs{{"a", Tensor({2, 3}, {1, 2, 3, 4, 5, 6})}};
    compare(graph, inputs, {{"product", Tensor({2, 2}, {58, 64, 139, 154})},
                            {"double", Tensor({2, 3}, {2, 4, 6, 8, 10, 12})}});
    const auto counts = Compiler{}.compile(graph).run(inputs).counters;
    check(counts.multiplications == 12 && counts.additions == 18 && counts.stores == 10,
          "rectangular matmul instruction counts");

    const Bindings transposed{{"a", Tensor({3, 2}, {1, 2, 3, 4, 5, 6})}};
    rejects([&] { ReferenceInterpreter{}.evaluate(graph, transposed); });
    rejects([&] { Compiler{}.compile(graph).run(transposed); });

    auto m = b.input("m", {2, 3}), n = b.input("n", {3, 2}), v = b.input("v", {1});
    rejects([&] { b.add(m, n); });
    rejects([&] { b.multiply(v, m); });
    rejects([&] { b.matmul(v, n); });
    rejects([&] { b.matmul(m, m); });
    rejects([] { TensorSpec{1, 2, 3}; });
    rejects([] { Tensor({}, {}); });

    GraphBuilder empty;
    auto l = empty.input("l", {2, 0}), r = empty.input("r", {0, 3});
    compare(empty.build({{"z", empty.matmul(l, r)}}),
            {{"l", Tensor({2, 0}, {})}, {"r", Tensor({0, 3}, {})}},
            {{"z", Tensor({2, 3}, {0, 0, 0, 0, 0, 0})}});
}
} // namespace

int main() {
    elementwise(Tensor({}, {3}), Tensor({}, {5}), Tensor({}, {6}), Tensor({}, {9}));
    elementwise({1, -2, 4}, {3, 0, 6}, {2, -4, 8}, {1, 4, 16});
    elementwise(Tensor({2, 2}, {1, -2, 3, 4}), Tensor({2, 2}, {3, 0, 5, 6}),
                Tensor({2, 2}, {2, -4, 6, 8}), Tensor({2, 2}, {1, 4, 9, 16}));
    Tensor source({1, 2}, {3, 4});
    Tensor moved = std::move(source);
    check(source.spec().count() == source.size() && moved == Tensor({1, 2}, {3, 4}),
          "moving a tensor broke the shape/data invariant");
    matrices();
    std::cout << "Core tensor checks passed\n";
}
