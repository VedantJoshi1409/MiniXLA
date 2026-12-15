#pragma once

#include "fixtures.hpp"
#include <iostream>
#include <sstream>

namespace examples {

inline std::string describe(const Results& outputs) {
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

inline int run(const Example& example, CompileOptions options = {}) {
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
