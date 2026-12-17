module demo;
import minixla;
import examples;
import <cstddef>;
import <string>;

namespace demo {
using namespace minixla;
namespace {

Example dead(int n) {
    GraphBuilder b;
    auto x = b.input("x", {2});
    auto shared = b.add(x, x);
    auto kept = b.multiply(shared, x);
    auto dead = b.multiply(shared, shared);
    if (n != 32) b.add(dead, x);
    auto other = b.add(shared, x);
    Fixture run{{{"x", {2, 3}}}, {{"a", {8, 18}}, {"b", {6, 9}}}};
    return {b.build({{"a", kept}, {"b", other}}), {run}};
}

Example duplicate() {
    GraphBuilder b;
    auto x = b.input("x", {2}), y = b.input("y", {2});
    auto a = b.add(x, y), alias = b.add(x, y);
    auto p = b.multiply(a, alias);
    auto q = b.add(alias, y);
    Fixture run{{{"x", {1, 2}}, {"y", {3, 4}}},
                {{"a", {4, 6}}, {"alias", {4, 6}}, {"p", {16, 36}}, {"q", {7, 10}}}};
    return {b.build({{"a", a}, {"alias", alias}, {"p", p}, {"q", q}}), {run}};
}

Example distinct() {
    GraphBuilder b;
    auto x = b.input("x", {2}), y = b.input("y", {2});
    auto two = b.constant(Tensor({}, {2})), three = b.constant(Tensor({}, {3}));
    auto a = b.add(x, two), other = b.add(y, two), offset = b.add(x, three);
    Fixture run{{{"x", {1, 2}}, {"y", {5, 6}}},
                {{"a", {3, 4}}, {"other", {7, 8}}, {"offset", {4, 5}}}};
    return {b.build({{"a", a}, {"other", other}, {"offset", offset}}), {run}};
}

Example fold(int n) {
    GraphBuilder b;
    auto two = b.constant(Tensor({}, {2}));
    if (n == 38) {
        auto sum = b.add(two, b.constant(Tensor({}, {3})));
        return {b.build({{"s", sum}}), {Fixture{{}, {{"s", Tensor({}, {5})}}}}};
    }
    auto scaled = b.multiply(two, b.constant(Tensor{1, 3}));
    if (n == 39) return {b.build({{"v", scaled}}), {Fixture{{}, {{"v", {2, 6}}}}}};
    auto shift = b.add(scaled, two);
    auto y = b.add(b.input("x", {2}), shift);
    return {b.build({{"y", y}}), {Fixture{{{"x", {1, 2}}}, {{"y", {5, 10}}}}}};
}

void changes(Check& check, const PassReport& pass, std::size_t count) {
    check.expect(std::to_string(count) + " " + pass.action,
                 std::to_string(pass.changed) + " " + pass.action);
}
} // namespace

void optimization(int n, Check& check) {
    if (n <= 34) {
        auto result = check.run(dead(n), {false, false, true});
        const auto& pass = result.report.passes.at(0);
        changes(check, pass, n == 32 ? 1 : 2);
        check.contains(pass.graphIR, "add %0 %0");
        check.contains(pass.graphIR, "output \"b\" = %3");
        check.expect("6 stores", std::to_string(result.counters.stores) + " stores");
    } else if (n <= 37) {
        auto example = n == 37 ? distinct() : duplicate();
        auto result = check.run(example, {false, true, false});
        if (n == 36 && check.recording()) check.run(example);
        const auto& pass = result.report.passes.at(0);
        changes(check, pass, n == 37 ? 0 : 1);
        if (n == 36) {
            check.contains(result.report.originalIR, "multiply %2 %3");
            check.contains(pass.graphIR, "multiply %2 %2");
            check.contains(pass.graphIR, "add %2 %1");
            check.contains(pass.graphIR, "output \"a\" = %2");
            check.contains(pass.graphIR, "output \"alias\" = %2");
        }
    } else if (n <= 40) {
        auto result = check.run(fold(n), {true, false, false});
        const auto& pass = result.report.passes.at(0);
        changes(check, pass, n == 40 ? 2 : 1);
        if (n == 38) check.contains(pass.graphIR, "constant [5] : scalar");
        if (n == 39) check.contains(pass.graphIR, "constant [2, 6] : [2]");
        if (n == 40) {
            check.contains(pass.graphIR, "constant [4, 8] : [2]");
            check.contains(pass.graphIR, "add %4 %3");
        }
        check.expect(n == 40 ? "2 stores" : "0 stores",
                     std::to_string(result.counters.stores) + " stores");
    } else {
        auto example = examples::branched();
        auto result = check.run(example, {});
        if (check.recording()) check.run(example);
        const auto& passes = result.report.passes;
        changes(check, passes.at(0), 1);
        changes(check, passes.at(1), 2);
        changes(check, passes.at(2), 3);
        check.contains(passes[0].graphIR, "%4 = constant [5]");
        check.contains(passes[1].graphIR, "multiply %4 %4");
        check.contains(passes[2].graphIR, "multiply %2 %2");
        check.expect("6 stores", std::to_string(result.counters.stores) + " stores");
    }
}

void clients(int n, Check& check, CompileOptions passes) {
    if (n == 42) check.run(examples::arithmetic(), passes);
    else if (n == 43) check.run(examples::bias(), passes);
    else if (n == 44) check.run(examples::branched(), passes);
    else if (n == 46) {
        auto result = check.run(examples::branched(), passes);
        std::string expected, observed;
        if (passes.constantFolding) expected += "folded=1 ";
        if (passes.cse) expected += passes.constantFolding ? "merged=2 " : "merged=0 ";
        if (passes.deadCodeElimination) expected += passes.constantFolding ? "removed=3 " : "removed=1 ";
        for (const auto& pass : result.report.passes)
            observed += pass.action + "=" + std::to_string(pass.changed) + " ";
        if (!expected.empty()) expected.pop_back();
        if (!observed.empty()) observed.pop_back();
        check.expect(expected.empty() ? "no passes" : expected, observed.empty() ? "no passes" : observed);
    } else {
        auto network = examples::network();
        if (n == 45) network.runs.pop_back();
        check.run(network, passes);
    }
}

} // namespace demo
