#include "../examples/run.hpp"
#include <minixla/llvm.hpp>
#include <algorithm>
#include <stdexcept>
#include <string_view>

extern "C" void minixla_run(float** buffers);

namespace {
using namespace minixla;

examples::Example selectExample(std::string_view name) {
    if (name == "42") return examples::arithmetic();
    if (name == "43") return examples::bias();
    if (name == "44") return examples::branched();
    if (name == "47") return examples::network();
    throw std::invalid_argument("unknown native fixture");
}

void compare(const examples::Example& example) {
    auto program = Compiler{}.compile(example.graph);
    auto layout = emitLLVM(program).buffers;
    std::vector<std::vector<float>> storage;
    std::vector<float*> addresses;
    for (const auto& slot : layout) {
        storage.emplace_back(slot.spec.count(), -999);
        addresses.push_back(storage.back().data());
    }
    for (const auto& fixture : example.runs) {
        for (std::size_t i = 0; i < layout.size(); ++i) {
            if (layout[i].inputName) {
                const auto& input = fixture.inputs.at(*layout[i].inputName);
                if (input.spec() != layout[i].spec) throw std::runtime_error("wrong input shape");
                std::copy(input.values().begin(), input.values().end(), storage[i].begin());
            }
        }
        minixla_run(addresses.data());
        Results native;
        for (std::size_t i = 0; i < layout.size(); ++i) {
            for (const auto& name : layout[i].outputNames)
                native.emplace(name, Tensor(layout[i].spec, storage[i]));
        }
        auto reference = ReferenceInterpreter{}.evaluate(example.graph, fixture.inputs);
        auto interpreted = program.run(fixture.inputs);
        std::cout << "Expected   " << examples::describe(fixture.expected)
                  << "\nReference  " << examples::describe(reference)
                  << "\nLowered    " << examples::describe(interpreted.outputs)
                  << "\nNative     " << examples::describe(native) << '\n';
        if (native != fixture.expected || native != reference || native != interpreted.outputs)
            throw std::runtime_error("native comparison failed");
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("expected a native fixture");
    compare(selectExample(argv[1]));
    std::cout << "LLVM " << argv[1] << " passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
