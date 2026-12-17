import minixla;
import examples;
import minixla.llvm;
import <algorithm>;
import <cmath>;
import <cstddef>;
import <exception>;
import <iostream>;
import <limits>;
import <stdexcept>;
import <string_view>;
import <vector>;

extern "C" void minixla_run(float** buffers);

namespace {
using namespace minixla;

examples::Example selectExample(std::string_view name) {
    if (name == "42") return examples::arithmetic();
    if (name == "43") return examples::bias();
    if (name == "44") return examples::branched();
    if (name == "47") return examples::network();
    if (name == "51") return examples::retrieval(true);
    if (name == "48" || name == "49") {
        auto example = examples::retrieval();
        const auto nan = std::numeric_limits<float>::quiet_NaN();
        const auto inf = std::numeric_limits<float>::infinity();
        example.runs.push_back({
            {{"queries", Tensor({2, 2}, {1, 1, -1, 1})},
             {"candidates", Tensor({2, 5}, {inf, -inf, nan, 0, 4, 0, 0, 0, -1, 0})}},
            {{"scores", Tensor({2, 2}, {inf, 4, inf, -1})}, {"indices", Tensor({2, 2}, {0, 4, 1, 3})}}});
        // a row of NaNs must still replace all the old ranks
        example.runs.push_back({
            {{"queries", Tensor({2, 2}, {nan, 1, 1, 1})},
             {"candidates", Tensor({2, 5}, {-inf, -inf, nan, nan, nan, 1, 1, 1, 1, 1})}},
            {{"scores", Tensor({2, 2}, {nan, nan, -inf, -inf})}, {"indices", Tensor({2, 2}, {0, 1, 0, 1})}}});
        return example;
    }
    throw std::invalid_argument("unknown native fixture");
}

bool matches(const Results& actual, const Results& expected) {
    if (actual.size() != expected.size()) return false;
    for (const auto& [name, tensor] : expected) {
        const auto& result = actual.at(name);
        if (result.spec() != tensor.spec()) return false;
        for (std::size_t i = 0; i < tensor.size(); ++i) {
            const float a = result[i], b = tensor[i];
            if (std::isnan(a) && std::isnan(b)) continue;
            if (a != b || std::signbit(a) != std::signbit(b)) return false;
        }
    }
    return true;
}

void compare(const examples::Example& example, CompileOptions options, bool present) {
    auto program = Compiler{}.compile(example.graph, options);
    auto layout = emitLLVM(program).buffers;
    std::vector<std::vector<float>> storage;
    std::vector<float*> addresses;
    for (const auto& slot : layout) {
        storage.emplace_back(slot.spec.count(), -999);
        addresses.push_back(storage.back().data());
    }
    std::vector<Results> samples;
    int call = 0;
    for (const auto& fixture : example.runs) {
        ++call;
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
        bool passed = matches(native, fixture.expected) && matches(native, reference) &&
                      matches(native, interpreted.outputs);
        if (!present || !passed) {
            if (present) std::cout << "Native call " << call << '\n';
            std::cout << "Expected   " << examples::describe(fixture.expected)
                      << "\nReference  " << examples::describe(reference)
                      << "\nLowered    " << examples::describe(interpreted.outputs)
                      << "\nNative     " << examples::describe(native) << '\n';
        }
        if (!passed) throw std::runtime_error("native comparison failed");
        if (present && call <= 2) samples.push_back(native);
    }
    // publish the two finite calls only after all native assertions have passed
    for (const auto& sample : samples) {
        for (const auto& [name, tensor] : sample) {
            std::cout << name << ' ' << tensor.spec().describe();
            for (float value : tensor.values()) std::cout << ' ' << value;
            std::cout << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    const bool present = argc == 3 && std::string_view{argv[2]} == "--present";
    if (!present && argc != 2) throw std::invalid_argument("expected a native fixture");
    const std::string_view name{argv[1]};
    compare(selectExample(name), {.fuseMatmulTopK = name == "49" || name == "51", .blockSize = 2}, present);
    if (!present) std::cout << "LLVM " << argv[1] << " passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
