export module examples;
import minixla;
import <cstddef>;
import <iostream>;
import <sstream>;
import <string>;
import <vector>;

namespace examples {
using namespace minixla;

export struct Fixture {
    Bindings inputs;
    Results expected;
};

export struct Example {
    Graph graph;
    std::vector<Fixture> runs;
};

export inline Example arithmetic() {
    GraphBuilder b;
    auto x = b.input("x", {3});
    auto two = b.constant(Tensor({}, {2}));
    auto one = b.constant(Tensor({}, {1}));
    auto y = b.add(b.multiply(x, two), one);
    Fixture run{{{"x", {-2, 0, 3}}}, {{"y", {-3, 1, 7}}}};
    return {b.build({{"y", y}}), {run}};
}

export inline Example bias() {
    GraphBuilder b;
    auto x = b.input("X", {2, 3});
    auto w = b.constant(Tensor({3, 2}, {7, 8, 9, 10, 11, 12}));
    auto bias = b.constant(Tensor({2, 2}, {1, -1, 2, -2}));
    auto y = b.add(b.matmul(x, w), bias);
    Fixture run{{{"X", Tensor({2, 3}, {1, 2, 3, 4, 5, 6})}},
                {{"Y", Tensor({2, 2}, {59, 63, 141, 152})}}};
    return {b.build({{"Y", y}}), {run}};
}

export inline Example branched() {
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
    Fixture run{{{"x", {1, 2, 3}}},
                {{"first", {6, 7, 8}}, {"second", {6, 7, 8}}, {"square", {36, 49, 64}}}};
    return {b.build({{"first", first}, {"second", second}, {"square", square}}), {run}};
}

export inline Example network() {
    GraphBuilder b;
    auto x = b.input("X", {1, 2});
    auto w1 = b.constant(Tensor({2, 3}, {1, 0, 2, 0, 1, -1}));
    auto b1 = b.constant(Tensor({1, 3}, {1, -1, 2}));
    auto w2 = b.constant(Tensor({3, 2}, {1, 2, -1, 1, 2, 0}));
    auto b2 = b.constant(Tensor({1, 2}, {3, -2}));
    auto h = b.add(b.matmul(x, w1), b1);
    auto y = b.add(b.matmul(h, w2), b2);
    Fixture first{{{"X", Tensor({1, 2}, {2, 3})}},
                  {{"H", Tensor({1, 3}, {3, 2, 3})}, {"Y", Tensor({1, 2}, {10, 6})}}};
    Fixture second{{{"X", Tensor({1, 2}, {-1, 2})}},
                   {{"H", Tensor({1, 3}, {0, 1, -2})}, {"Y", Tensor({1, 2}, {-2, -1})}}};
    return {b.build({{"H", h}, {"Y", y}}), {first, second}};
}

export inline Example retrieval(bool returnMatrix = false) {
    GraphBuilder b;
    auto queries = b.input("queries", {2, 2});
    auto candidates = b.input("candidates", {2, 5});
    auto matrix = b.matmul(queries, candidates);
    auto [scores, indices] = b.topK(matrix, 2);
    NamedValues outputs{{"scores", scores}, {"indices", indices}};

    // columns 0, 3 and 4 tie for second place in the first query
    const Tensor data({2, 5}, {3, 5, 1, 3, 3, -1, -5, 2, 2, -1});
    Fixture first{{{"queries", Tensor({2, 2}, {1, 0, 0, 1})}, {"candidates", data}},
                  {{"scores", Tensor({2, 2}, {5, 3, 2, 2})}, {"indices", Tensor({2, 2}, {1, 0, 2, 3})}}};
    Fixture second{{{"queries", Tensor({2, 2}, {-1, 0, 1, 1})}, {"candidates", data}},
                   {{"scores", Tensor({2, 2}, {-1, -3, 5, 3})}, {"indices", Tensor({2, 2}, {2, 0, 3, 2})}}};
    if (returnMatrix) {
        outputs.emplace("matrix", matrix);
        first.expected.emplace("matrix", data);
        second.expected.emplace("matrix", Tensor({2, 5}, {-3, -5, -1, -3, -3, 2, 0, 3, 5, 2}));
    }
    return {b.build(outputs), {first, second}};
}

export inline std::string describe(const Results& outputs) {
    std::ostringstream text;
    for (const auto& [name, tensor] : outputs) {
        if (name != outputs.begin()->first) text << ' ';
        text << name << "=[";
        for (std::size_t i = 0; i < tensor.size(); ++i) {
            if (i) text << ", ";
            text << tensor[i];
        }
        text << ']';
    }
    return text.str();
}

export inline int run(const Example& example, CompileOptions options = {}) {
    auto program = Compiler{}.compile(example.graph, options);
    for (const auto& fixture : example.runs) {
        auto reference = ReferenceInterpreter{}.evaluate(example.graph, fixture.inputs);
        auto actual = program.run(fixture.inputs);
        std::cout << "Inputs     " << describe(fixture.inputs)
                  << "\nExpected   " << describe(fixture.expected)
                  << "\nReference  " << describe(reference)
                  << "\nCompiled   " << describe(actual.outputs) << '\n';
        if (reference != fixture.expected || actual.outputs != reference) {
            std::cerr << "FAIL\n";
            return 1;
        }
    }
    std::cout << "PASS\n";
    return 0;
}

} // namespace examples
