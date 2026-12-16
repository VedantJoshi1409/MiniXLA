module demo;
import minixla;
import minixla.llvm;
import examples;
import <fstream>;
import <iostream>;
import <stdexcept>;
import <string>;

namespace demo {
using namespace minixla;

Observation Check::run(const Example& example, CompileOptions passes, bool showData) {
    Observation result;
    passes.captureIR = true;
    auto& report = result.report;
    const auto program = Compiler{}.compile(example.graph, passes, report);
    result.memory = program.memory();
    if (!options.llvm.empty()) {
        std::ofstream file{options.llvm};
        file << emitLLVM(program).ir;
        file.close();
        if (!file) throw std::runtime_error("cannot write " + options.llvm);
    }
    if (options.ir) {
        details << "\nOriginal\n" << report.originalIR;
        for (const auto& pass : report.passes)
            details << "After " << pass.name << '\n' << pass.graphIR;
        details << "Lowered\n" << report.loweredIR;
    }
    if (options.reports)
        details << '\n' << (report.passes.empty() ? "No passes\n" : "") << report.format();
    if (options.memory && showData) details << '\n' << result.memory.format();

    for (const auto& fixture : example.runs) {
        if (showData && !fixture.inputs.empty() && (example.runs.size() > 1 || options.number))
            details << (options.number ? "\n  " : " | ") << examples::describe(fixture.inputs);
        auto actual = program.run(fixture.inputs);
        auto reference = ReferenceInterpreter{}.evaluate(example.graph, fixture.inputs);
        result.counters = actual.counters;
        const auto expected = examples::describe(fixture.expected);
        if (showData || actual.outputs != fixture.expected)
            expect(expected, examples::describe(actual.outputs));
        if (options.compare || reference != actual.outputs)
            details << " | reference " << examples::describe(reference);
        if (options.counters) details << " | " << actual.counters.format();
        // compare names and shapes too, even if the flattened values look alike
        if (actual.outputs != fixture.expected || reference != actual.outputs) {
            details << " | output name, shape or value mismatch";
            passed = false;
        }
    }
    return result;
}

bool Check::show(int number, const std::string& title) const {
    std::cout << number << (passed ? " PASS " : " FAIL ") << title << details.str() << '\n';
    return passed;
}

} // namespace demo
