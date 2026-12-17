export module demo;
import minixla;
import examples;
import <optional>;
import <sstream>;
import <stdexcept>;
import <string>;
import <vector>;

export namespace demo {
using namespace minixla;
using examples::Example;
using examples::Fixture;

struct Options {
    int number = 0;
    std::string llvm;
    CompileOptions passes{.blockSize = 2};
    std::optional<bool> fusion;
    bool memory = false, coreOnly = false, extensionOnly = false;
    bool ir = false, reports = false, counters = false, compare = false;
};

struct Sample {
    Results expected, reference, compiled;
};

struct Observation {
    CompilationReport report;
    ExecutionCounters counters;
    MemoryUsage memory;
    std::vector<Sample> runs;
};

struct Evidence {
    std::vector<Observation> programs;
    std::vector<std::string> received;
    std::string failure, llvm, client;
    int compilations = 0, executions = 0;
};

class Check {
    const Options& options;
    std::ostringstream details;
    bool passed = true;
    Evidence* evidence;
public:
    explicit Check(const Options& options, Evidence* evidence = nullptr)
        : options{options}, evidence{evidence} {}

    bool recording() const { return evidence != nullptr; }
    bool ok() const { return passed; }

    void note(const std::string& text) { details << "\n  " << text; }

    void expect(const std::string& expected, const std::string& actual) {
        details << (options.number ? "\n  " : " | ") << "expected " << expected << ", got " << actual;
        if (evidence) evidence->received.push_back(actual);
        if (expected != actual) {
            if (evidence && evidence->failure.empty())
                evidence->failure = "Expected   " + expected + "\nReceived   " + actual;
            passed = false;
        }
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

    Observation run(const Example& example, CompileOptions passes = {false, false, false},
                    bool showData = true);
    bool show(int number, const std::string& title) const;
};

int present(bool pause);
void evaluate(int n, Check& check, const Options& options);
void core(int n, Check& check);
void optimization(int n, Check& check);
void clients(int n, Check& check, CompileOptions passes);
void retrieval(int n, Check& check, const Options& options);

} // namespace demo

namespace demo {

struct Presentation {
    Evidence checks[52];
    Evidence pipeline, ranking, fallback;
    bool seen[52]{};
    int current = 0;
    minixla::CompileOptions passes;
    bool fused = true, matrix = true;
    int width = 2;
    bool failed = false;

    std::string need(std::initializer_list<int> numbers, const std::string& question);
    const Observation& plan(int n, int index = 0) const;
    std::string screen(int page);
    bool toggle(int page, int key);
    const Sample& run(int n, int call = 0) const;
    std::string graphs(int page);
    std::string loops(int page);
    std::string optimizations(int page);
    std::string clients(int page);
    std::string fusion(int page);
    std::string llvm();
    std::string finish();
};

std::string failure(const std::string& message, int limit);
std::string native(int number, const Evidence& evidence);
std::string artifact(int number, const Evidence& evidence);

} // namespace demo
