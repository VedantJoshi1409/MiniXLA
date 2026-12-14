#pragma once

#include "../examples/run.hpp"
#include <stdexcept>

namespace demo {
using namespace minixla;
using examples::Example;
using examples::Fixture;

struct Options {
    int number = 0;
    std::string llvm;
    CompileOptions passes;
    bool ir = false, reports = false, counters = false, compare = false;
};

struct Observation {
    CompilationReport report;
    ExecutionCounters counters;
};

class Check {
    const Options& options;
    std::ostringstream details;
    bool passed = true;
public:
    explicit Check(const Options& options) : options{options} {}

    void expect(const std::string& expected, const std::string& actual) {
        details << (options.number ? "\n  " : " | ") << "expected " << expected << ", got " << actual;
        if (expected != actual) passed = false;
    }

    void contains(const std::string& text, const std::string& part) {
        auto pos = text.find(part);
        if (pos == std::string::npos) expect(part, "<missing>");
        else if (options.number && !options.ir) details << "\n  found " << part;
    }

    void rejects(const std::string& message, auto action) {
        try { action(); }
        catch (const std::logic_error& error) {
            expect(message, error.what());
            return;
        }
        expect(message, "accepted");
    }

    Observation run(const Example& example, CompileOptions passes = {false, false, false});
    bool show(int number, const std::string& title) const;
};

void core(int n, Check& check);
void optimization(int n, Check& check);
void clients(int n, Check& check, CompileOptions passes);

} // namespace demo
