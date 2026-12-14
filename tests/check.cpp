#include <minixla/minixla.hpp>
#include <minixla/loop_ir.hpp>
#include <stdexcept>
#include <iostream>
#include <utility>

using namespace minixla;

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// walk the body once to inspect the compiled steps
struct Trace final : InstructionVisitor {
    std::string steps;
    void visit(const BufferDecl& decl) override {
        if (decl.inputName) steps += *decl.inputName + " ";
        for (const auto& name : decl.outputNames) steps += name + " ";
    }
    void visit(const ForLoop& loop) override {
        require(loop.end == 3, "wrong loop length");
        steps += "loop ";
        loop.body.walk(*this);
    }
    void visit(const Assign&) override { steps += "assign "; }
    void visit(const Load&) override { steps += "load "; }
    void visit(const BinaryOp& op) override {
        require(op.op == ArithmeticOp::Add, "wrong arithmetic");
        steps += "add ";
    }
    void visit(const IndexToFloat&) override { steps += "convert "; }
    void visit(const CompareSwap&) override { steps += "compare-swap "; }
    void visit(const Store&) override { steps += "store"; }
};

void expectDiagnostic(const std::string& expected, auto action) {
    try {
        action();
    } catch (const std::invalid_argument& error) {
        require(error.what() == expected, error.what());
        std::cout << "Rejected: " << error.what() << '\n';
        return;
    }
    throw std::runtime_error("accepted bad input: " + expected);
}

void checkBindings(const auto& evaluate) {
    expectDiagnostic("missing input 'y'", [&] {
        evaluate(Bindings{{"x", {1, 2, 3}}});
    });
    expectDiagnostic("input 'x': expected length 3, got 2", [&] {
        evaluate(Bindings{{"x", {1, 2}}, {"y", {4, 5, 6}}});
    });
}

void checkConstantSnapshots() {
    GraphBuilder builder;
    Tensor matrix({1, 2}, {3, 4});
    Tensor vector{5, 6};
    const Results expected{{"matrix", matrix}, {"vector", vector}};
    float& alias = matrix[0];
    const auto m = builder.constant(std::move(matrix));
    const auto v = builder.constant(vector);
    vector[1] = 17;
    const auto graph = builder.build({{"matrix", m}, {"vector", v}});

    alias = 42;
    const ReferenceInterpreter reference;
    require(reference.evaluate(graph, {}) == expected, "constant changed before compilation");
    const auto program = Compiler{}.compile(graph);
    alias = -1;
    require(reference.evaluate(graph, {}) == expected, "constant changed after compilation");
    require(program.run({}).outputs == expected, "wrong compiled constants");
    require(program.run({}).outputs == expected, "wrong constants on second run");
}

Graph buildSum() {
    GraphBuilder builder;
    const auto x = builder.input("x", {3});
    const auto y = builder.input("y", {3});
    return builder.build({{"sum", builder.add(x, y)}});
}

} // namespace

int main() {
    checkConstantSnapshots();
    {
        GraphBuilder literals;
        const Tensor scalar({}, {2});
        const Tensor vector{1, 2, 3};
        const Tensor matrix({2, 2}, {1, 2, 3, 4});
        const auto graph = literals.build({{"s", literals.constant(scalar)},
            {"v", literals.constant(vector)}, {"m", literals.constant(matrix)}});
        const Results expected{{"s", scalar}, {"v", vector}, {"m", matrix}};
        require(ReferenceInterpreter{}.evaluate(graph, {}) == expected, "constant shapes");
        require(Compiler{}.compile(graph).run({}).outputs == expected, "constant buffers");
        expectDiagnostic("data size differs from shape [2,2]", [] { Tensor({2, 2}, {1, 2}); });
    }

    std::cout << "Reference checks\n";
    const auto graph = buildSum();
    checkBindings([&](const Bindings& inputs) {
        ReferenceInterpreter{}.evaluate(graph, inputs);
    });

    std::cout << "Lowered checks\n";
    // the temporary graph is gone before the first run
    const auto program = Compiler{}.compile(buildSum());
    checkBindings([&](const Bindings& inputs) { program.run(inputs); });
    Trace trace;
    program.accept(trace);
    require(trace.steps == "x y sum loop load load add store", "wrong loop body");

    const auto first = program.run({{"y", {4, 5, 6}}, {"x", {1, 2, 3}}});
    const auto second = program.run({{"x", {3, -2, 1}}, {"y", {1, 2, -1}}});
    require(first.outputs.at("sum") == Tensor{5, 7, 9}, "first result changed");
    require(second.outputs.at("sum") == Tensor{4, 0, 0}, "wrong second result");
    const auto& counts = second.counters;
    require(counts.loads == 6 && counts.additions == 3 && counts.stores == 3,
            "wrong per-run instruction counts");

    GraphBuilder builder;
    const auto x = builder.input("x", {2});
    const auto y = builder.input("y", {3});
    expectDiagnostic("elementwise operands must match or be scalar", [&] { builder.add(x, y); });
    expectDiagnostic("duplicate input 'x'", [&] { builder.input("x", {2}); });
    const auto twice = builder.add(x, x);
    const auto shared = builder.build({{"x", x}, {"twice", twice}, {"total", builder.add(twice, x)}});
    expectDiagnostic("value belongs to a different graph", [&] { builder.add(x, x); });
    const Bindings inputs{{"x", {1, 2}}, {"y", {3, 4, 5}}};
    const Results expected{{"x", {1, 2}}, {"twice", {2, 4}}, {"total", {3, 6}}};
    require(ReferenceInterpreter{}.evaluate(shared, inputs) == expected, "bad reference mapping");
    require(Compiler{}.compile(shared).run(inputs).outputs == expected, "bad buffer mapping");
    std::cout << "All checks passed\n";
}
