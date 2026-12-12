#include "invalid.hpp"
#include <iostream>
#include <stdexcept>

using namespace minixla;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void rejects(auto action, const std::string& message) {
    try { action(); }
    catch (const std::logic_error& error) {
        require(message == error.what(), error.what());
        return;
    }
    throw std::runtime_error("expected " + message);
}

void snapshots() {
    GraphBuilder b;
    auto x = b.input("x", {3});
    auto two = b.constant(Tensor({}, {2}));
    auto three = b.constant(Tensor({}, {3}));
    auto five = b.constant(Tensor({}, {5}));
    auto first = b.add(x, b.add(two, three));
    auto second = b.add(x, five);
    auto square = b.multiply(first, second);
    b.multiply(x, x);
    auto graph = b.build({{"first", first}, {"second", second}, {"square", square}});
    CompilationReport report;
    auto program = Compiler{}.compile(graph, {.captureIR = true}, report);
    require(report.originalIR == printGraph(graph) && report.passes.size() == 3, "missing trace");
    require(report.originalIR.find("%4 = add %1 %2 : scalar") != std::string::npos, "original");
    require(report.passes[0].graphIR.find("%4 = constant [5] : scalar") != std::string::npos, "fold");
    const auto& shared = report.passes[1].graphIR;
    require(shared.find("multiply %4 %4") != std::string::npos &&
            shared.find("output \"first\" = %4\noutput \"second\" = %4") != std::string::npos, "cse");
    require(report.passes[2].graphIR.find("multiply %0 %0") == std::string::npos, "dce");
    require(report.loweredIR == printLoopIR(program) &&
            report.loweredIR.find("output \"first\" output \"second\"") != std::string::npos,
            "missing output aliases");
    Compiler{}.compile(graph, {}, report);
    require(report.originalIR.empty() && report.loweredIR.empty() && report.passes[0].graphIR.empty(),
            "retained trace");
}
} // namespace

int main() {
    snapshots();
    rejects([] { invalid::dependency(false); }, "missing dependency at node 1");
    rejects([] { invalid::dependency(true); }, "cycle or forward dependency at node 1");
    rejects([] { invalid::access(false); }, "out of bounds access to b0");
    rejects([] { invalid::access(true); }, "out of bounds access to b0");
    detail::LoopIR ir;
    ir.buffers.push_back({0, {1}, {}, {}, {"out"}});
    ir.localCount = 1;
    ir.root.emit(std::make_unique<Store>(0, Index{}, 0));
    rejects([&] { ir.validate(); }, "undefined scalar t0");
    ir.buffers.front().initializer = Tensor{1, 2};
    rejects([&] { ir.validate(); }, "initializer shape mismatch");
    std::cout << "Inspection checks passed\n";
}
