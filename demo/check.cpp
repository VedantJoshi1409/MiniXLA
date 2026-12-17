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

void evaluate(int n, Check& check, const Options& options) {
    if (n <= 31) core(n, check);
    else if (n <= 41) optimization(n, check);
    else if (n <= 47) clients(n, check, options.passes);
    else retrieval(n, check, options);
}

static std::string difference(const Results& expected, const Results& actual) {
    std::string message;
    for (const auto& [name, value] : expected) {
        message += "\nExpected   " + value.spec().describe() + " " + examples::describe({{name, value}});
        if (actual.contains(name)) {
            const auto& got = actual.at(name);
            message += "\nReceived   " + got.spec().describe() + " " + examples::describe({{name, got}});
        } else message += "\nReceived   missing output " + name;
    }
    for (const auto& [name, value] : actual)
        if (!expected.contains(name)) message += "\nUnexpected output " + name;
    return message;
}

Observation Check::run(const Example& example, CompileOptions passes, bool showData) {
    Observation result;
    passes.captureIR = true;
    auto& report = result.report;
    if (evidence) ++evidence->compilations;
    const auto program = Compiler{}.compile(example.graph, passes, report);
    result.memory = program.memory();
    if (evidence && evidence->programs.empty()) {
        switch (options.number) {
        case 42: case 43: case 44: case 47: case 48: case 49: case 51:
            evidence->llvm = emitLLVM(program).ir;
            break;
        }
    }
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
        if (evidence) ++evidence->executions;
        auto actual = program.run(fixture.inputs);
        auto reference = ReferenceInterpreter{}.evaluate(example.graph, fixture.inputs);
        result.counters = actual.counters;
        if (evidence) {
            result.runs.push_back({fixture.expected, reference, actual.outputs});
            if (evidence->failure.empty() && reference != fixture.expected)
                evidence->failure = "Reference run " + std::to_string(result.runs.size()) +
                                    difference(fixture.expected, reference);
            if (evidence->failure.empty() && actual.outputs != fixture.expected)
                evidence->failure = "Compiled run " + std::to_string(result.runs.size()) +
                                    difference(fixture.expected, actual.outputs);
        }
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
    if (evidence) evidence->programs.push_back(result);
    return result;
}

bool Check::show(int number, const std::string& title) const {
    std::cout << number << (passed ? " PASS " : " FAIL ") << title << details.str() << '\n';
    return passed;
}

} // namespace demo
