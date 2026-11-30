#include <minixla/minixla.hpp>
#include <minixla/loop_ir.hpp>
#include <stdexcept>

using namespace minixla;

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// walk the body once to inspect the compiled steps
struct Trace final : InstructionVisitor {
    std::string steps;
    void visit(const BufferDecl&) override { steps += "buffer "; }
    void visit(const ForLoop& loop) override {
        require(loop.end == 3, "wrong loop length");
        steps += "loop ";
        loop.body.walk(*this);
    }
    void visit(const Load&) override { steps += "load "; }
    void visit(const BinaryOp& op) override {
        require(op.op == ArithmeticOp::Add, "wrong arithmetic");
        steps += "add ";
    }
    void visit(const Store&) override { steps += "store"; }
};

Program compileSum() {
    GraphBuilder builder;
    const auto x = builder.input("x", {3});
    const auto y = builder.input("y", {3});
    auto graph = builder.build({{"sum", builder.add(x, y)}});
    // the program must outlive both the graph and builder
    return Compiler{}.compile(graph);
}

} // namespace

int main() {
    const auto program = compileSum();
    Trace trace;
    program.accept(trace);
    require(trace.steps == "buffer buffer buffer loop load load add store", "wrong loop body");

    const auto first = program.run({{"y", {4, 5, 6}}, {"x", {1, 2, 3}}});
    const auto second = program.run({{"x", {3, -2, 1}}, {"y", {1, 2, -1}}});
    require(first.outputs.at("sum") == Tensor{5, 7, 9}, "first result changed");
    require(second.outputs.at("sum") == Tensor{4, 0, 0}, "wrong second result");
    const auto& counts = second.counters;
    require(counts.loads == 6 && counts.additions == 3 && counts.stores == 3,
            "wrong per-run instruction counts");
}
