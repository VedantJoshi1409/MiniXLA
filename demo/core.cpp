module demo;
import minixla;
import examples;
import invalid;
import <string>;

namespace demo {
using namespace minixla;
namespace {

Example sum() {
    GraphBuilder b;
    auto x = b.input("x", {3}), y = b.input("y", {3});
    Fixture run{{{"y", {4, 5, 6}}, {"x", {1, 2, 3}}}, {{"sum", {5, 7, 9}}}};
    return {b.build({{"sum", b.add(x, y)}}), {run}};
}

Example literals() {
    GraphBuilder b;
    Results values{{"s", Tensor({}, {3})}, {"v", {4, 5}}, {"m", Tensor({1, 2}, {6, 7})}};
    auto s = b.constant(values.at("s"));
    auto v = b.constant(values.at("v"));
    auto m = b.constant(values.at("m"));
    return {b.build({{"s", s}, {"v", v}, {"m", m}}), {Fixture{{}, values}}};
}

Example byRank(bool product) {
    GraphBuilder b;
    auto apply = [&](Value x) { return product ? b.multiply(x, x) : b.add(x, x); };
    auto s = apply(b.input("s", {}));
    auto v = apply(b.input("v", {2}));
    auto m = apply(b.input("m", {1, 2}));
    Bindings inputs{{"s", Tensor({}, {-3})}, {"v", {2, -1}}, {"m", Tensor({1, 2}, {3, 4})}};
    Results sums{{"s", Tensor({}, {-6})}, {"v", {4, -2}}, {"m", Tensor({1, 2}, {6, 8})}};
    Results products{{"s", Tensor({}, {9})}, {"v", {4, 1}}, {"m", Tensor({1, 2}, {9, 16})}};
    return {b.build({{"s", s}, {"v", v}, {"m", m}}), {Fixture{inputs, product ? products : sums}}};
}

Example broadcast() {
    GraphBuilder b;
    auto x = b.input("x", {2});
    auto two = b.constant(Tensor({}, {2}));
    auto left = b.add(two, x), right = b.add(x, two);
    auto ml = b.multiply(two, x), mr = b.multiply(x, two);
    Fixture run{{{"x", {-1, 3}}}, {{"a", {1, 5}}, {"b", {1, 5}}, {"c", {-2, 6}}, {"d", {-2, 6}}}};
    return {b.build({{"a", left}, {"b", right}, {"c", ml}, {"d", mr}}), {run}};
}

Example matrix() {
    GraphBuilder b;
    auto a = b.input("A", {2, 3}), w = b.input("W", {3, 2});
    Fixture run{{{"A", Tensor({2, 3}, {1, 2, 3, 4, 5, 6})},
                 {"W", Tensor({3, 2}, {7, 8, 9, 10, 11, 12})}},
                {{"Y", Tensor({2, 2}, {58, 64, 139, 154})}}};
    return {b.build({{"Y", b.matmul(a, w)}}), {run}};
}

Example shared() {
    GraphBuilder b;
    auto x = b.input("x", {2});
    auto twice = b.add(x, x);
    auto y = b.multiply(twice, twice);
    Fixture run{{{"x", {2, -3}}}, {{"x", {2, -3}}, {"twice", {4, -6}}, {"square", {16, 36}}}};
    return {b.build({{"x", x}, {"twice", twice}, {"square", y}}), {run}};
}

void diagnostics(int n, Check& check) {
    GraphBuilder b;
    auto m = b.input("m", {2, 3}), v = b.input("v", {3});
    if (n == 5) {
        check.rejects("elementwise operands must match or be scalar", [&] { b.add(m, v); });
        check.rejects("elementwise operands must match or be scalar", [&] { b.multiply(v, m); });
    } else if (n == 6) {
        auto w = b.input("w", {3, 4});
        auto graph = b.build({{"y", b.matmul(m, w)}});
        check.expect("[2,4]", ReferenceInterpreter{}.evaluate(graph,
            {{"m", Tensor::zeros({2, 3})}, {"w", Tensor::zeros({3, 4})}, {"v", Tensor::zeros({3})}})
            .at("y").spec().describe());
        auto a = b.input("a", {2, 3}), x = b.input("x", {3});
        check.rejects("matmul inner dimensions differ", [&] { b.matmul(a, a); });
        check.rejects("matmul needs two matrices", [&] { b.matmul(x, a); });
    } else if (n == 7) {
        check.rejects("missing dependency at node 1", [] { invalid::dependency(false); });
        check.rejects("cycle or forward dependency at node 1", [] { invalid::dependency(true); });
    } else if (n == 8) {
        auto example = sum();
        auto evaluate = [&](const Bindings& inputs) {
            ReferenceInterpreter{}.evaluate(example.graph, inputs);
        };
        check.rejects("missing input 'y'", [&] { evaluate({{"x", {1, 2, 3}}}); });
        check.rejects("input 'x': expected length 3, got 2", [&] { evaluate({{"x", {1, 2}}}); });
        check.run(example);
    } else {
        check.rejects("out of bounds access to b0", [] { invalid::access(false); });
        check.rejects("out of bounds access to b0", [] { invalid::access(true); });
    }
}

void matmul(int n, Check& check) {
    auto result = check.run(matrix());
    const auto& ir = result.report.loweredIR;
    if (n == 20 || n == 30) {
        check.contains(ir, "for i0 in [0, 2)");
        check.contains(ir, "for i1 in [0, 2)");
        check.contains(ir, "for i2 in [0, 3)");
    }
    if (n == 21 || n == 30) {
        check.contains(ir, "load b0[i0 * 3 + i2]");
        check.contains(ir, "load b1[i2 * 2 + i1]");
        check.contains(ir, "store t6 -> b2[i0 * 2 + i1]");
    }
    if (n == 23 || n == 30) {
        check.contains(ir, "t6 = 0");
        check.contains(ir, "t6 = t6 + t5");
        check.expect("24 loads, 12 additions, 12 multiplications, 4 stores", result.counters.format());
    }
}
} // namespace

void core(int n, Check& check) {
    switch (n) {
    case 5: case 6: case 7: case 8: case 18:
        diagnostics(n, check);
        break;
    case 3: case 16: case 26: {
        auto result = check.run(literals());
        const auto& ir = result.report;
        if (n == 3) {
            check.contains(ir.originalIR, "constant [3] : scalar");
            check.contains(ir.originalIR, "constant [4, 5] : [2]");
            check.contains(ir.originalIR, "constant [6, 7] : [1,2]");
            check.rejects("data size differs from shape [2,2]", [] { Tensor({2, 2}, {1, 2}); });
        } else {
            check.contains(ir.loweredIR, "buffer b2 [1,2] constant [6, 7] output \"m\"");
            check.expect("0", std::to_string(result.counters.stores));
        }
        break;
    }
    case 4: case 11: case 29: {
        auto result = check.run(broadcast());
        const auto& ir = result.report;
        if (n == 4) {
            check.contains(ir.originalIR, "add %1 %0 : [2]");
            check.contains(ir.originalIR, "multiply %0 %1 : [2]");
            check.contains(printGraph(shared().graph), "add %0 %0 : [2]");
        }
        if (n == 29) {
            check.contains(ir.loweredIR, "load b1[0]");
            check.contains(ir.loweredIR, "load b0[i0]");
        }
        break;
    }
    case 9: case 10:
        check.run(byRank(n == 10));
        break;
    case 12: case 20: case 21: case 23: case 30:
        matmul(n, check);
        break;
    case 13: case 14: case 25: case 31: {
        auto result = check.run(shared());
        if (n == 25) {
            check.contains(result.report.loweredIR, "b0 [2] input \"x\" output \"x\"");
            check.contains(result.report.loweredIR, "b2 [2] output \"square\"");
        }
        if (n == 31) check.expect("4 stores", std::to_string(result.counters.stores) + " stores");
        break;
    }
    case 22: {
        GraphBuilder b;
        auto x = b.input("x", {}), two = b.constant(Tensor({}, {2}));
        auto y = b.multiply(b.add(x, two), two);
        Fixture run{{{"x", Tensor({}, {3})}}, {{"y", Tensor({}, {10})}}};
        check.run({b.build({{"y", y}}), {run}});
        break;
    }
    case 28: {
        auto result = check.run(byRank(true));
        check.contains(result.report.loweredIR, "for i4 in [0, 2)");
        check.contains(result.report.loweredIR, "t7 = t5 * t6");
        check.contains(result.report.loweredIR, "store t7 -> b3[i4]");
        break;
    }
    default: {
        auto result = check.run(sum());
        const auto& ir = result.report;
        if (n == 2) {
            check.contains(ir.originalIR, "input \"x\" : [3]");
            check.contains(ir.originalIR, "add %0 %1 : [3]");
            check.contains(ir.originalIR, "output \"sum\" = %2");
        }
        if (n == 15 || n == 27) {
            check.contains(ir.loweredIR, "buffer b2 [3] output \"sum\"");
            check.contains(ir.loweredIR, "t3 = t1 + t2");
        }
        if (n == 15 || n == 17 || n == 27) {
            check.contains(ir.loweredIR, "load b0[i0]");
            check.contains(ir.loweredIR, "load b1[i0]");
            check.contains(ir.loweredIR, "store t3 -> b2[i0]");
        }
        if (n == 15 || n == 19 || n == 27) check.contains(ir.loweredIR, "for i0 in [0, 3)");
        if (n == 19 || n == 24)
            check.expect("6 loads, 3 additions, 0 multiplications, 3 stores", result.counters.format());
    }
    }
}

} // namespace demo
