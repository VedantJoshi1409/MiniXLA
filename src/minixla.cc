export module minixla;
export import minixla.tensor;
export import :ir;
import <compare>;
import <cstddef>;
export import <map>;
import <memory>;
import <set>;
import <string>;
import <vector>;

namespace minixla {

export using Bindings = std::map<std::string, Tensor>;
export using Results = std::map<std::string, Tensor>;

namespace detail {
class GraphPass;
struct LoopIR;
struct GraphData;
struct GraphKey;
struct ValueId {
    std::size_t producer;
    std::size_t resultIndex = 0;
    auto operator<=>(const ValueId&) const = default;
};
}

export class Value {
    friend class GraphBuilder;
    // only the tiny identity token is shared, never the nodes
    std::shared_ptr<const detail::GraphKey> key;
    detail::ValueId id;

    Value(const std::shared_ptr<const detail::GraphKey>& key, detail::ValueId id)
        : key{key}, id{id} {}
};

export struct TopKResult {
    Value scores, indices;
};

export using NamedValues = std::map<std::string, Value>;

export class Graph {
    friend class GraphBuilder;
    friend class GraphVerifier;
    friend std::string printGraph(const Graph&);
    friend class ReferenceInterpreter;
    friend class Lowerer;
    friend class detail::GraphPass;
    std::unique_ptr<const detail::GraphData> data;
    explicit Graph(std::unique_ptr<detail::GraphData> data);
public:
    ~Graph();
    Graph(Graph&&) noexcept;
    Graph& operator=(Graph&&) noexcept;
};

export class GraphBuilder {
    std::unique_ptr<detail::GraphData> data;
    std::shared_ptr<const detail::GraphKey> key;
    std::set<std::string> inputNames;
    detail::ValueId resolve(const Value& value) const;
public:
    GraphBuilder();
    ~GraphBuilder();
    Value input(std::string name, TensorSpec spec);
    Value constant(const Tensor& data);
    Value multiply(const Value& x, const Value& y);
    Value matmul(const Value& x, const Value& y);
    Value add(const Value& x, const Value& y);
    // [rows, k], 1 <= k <= columns. zero-based float indices are exact up to 2^24
    // descending, NaNs last. ties (including signed zeros and NaNs) favour lower columns
    TopKResult topK(const Value& matrix, std::size_t k);
    Graph build(const NamedValues& outputs);
};

export class GraphVerifier {
public:
    void verify(const Graph& graph) const;
};

export class ReferenceInterpreter {
public:
    Results evaluate(const Graph& graph, const Bindings& inputs) const;
};

export struct ExecutionCounters {
    std::size_t loads = 0;
    std::size_t additions = 0;
    std::size_t multiplications = 0;
    std::size_t stores = 0;
    std::string format() const;
};

export struct RunResult {
    Results outputs;
    ExecutionCounters counters;
};

// per-run payloads. count each buffer once (inputs first, then named outputs)
// result copies include aliases. locals are the interpreter's scalar and index slots
export struct MemoryUsage {
    std::size_t inputBytes = 0, outputBytes = 0, constantBytes = 0;
    std::size_t temporaryBytes = 0, localBytes = 0, resultBytes = 0;
    std::size_t scratchBytes() const { return temporaryBytes + localBytes; }
    std::string format() const;
};

export class Program {
    friend class Compiler;
    std::unique_ptr<const detail::LoopIR> code;
    explicit Program(detail::LoopIR ir);
public:
    ~Program();
    Program(Program&&) noexcept;
    Program& operator=(Program&&) noexcept;
    MemoryUsage memory() const;
    RunResult run(const Bindings& inputs) const;
    void accept(InstructionVisitor& visitor) const;
};

export std::string printGraph(const Graph& graph);
export std::string printLoopIR(const Program& program);

export struct CompileOptions {
    bool constantFolding = true;
    bool cse = true;
    bool deadCodeElimination = true;
    bool captureIR = false;
    bool fuseMatmulTopK = false;
    std::size_t blockSize = 32; // candidate columns per block, 1 through 2^24 + 1
};

export struct PassReport {
    std::string name;
    std::string action;
    std::size_t changed;
    std::size_t nodesBefore, nodesAfter;
    std::string graphIR;
};

export struct CompilationReport {
    std::vector<PassReport> passes;
    std::string originalIR, loweredIR;
    std::size_t topKCount = 0, fusedTopK = 0;
    std::string format() const;
};

export class Compiler {
public:
    Program compile(const Graph& graph, CompileOptions options, CompilationReport& report) const;
    Program compile(const Graph& graph, CompileOptions options) const;
    Program compile(const Graph& graph) const;
};

} // namespace minixla

namespace minixla::detail {

// caller keeps the bindings alive while reading this vector
const Tensor& bindInput(const Bindings& inputs, const std::string& name, TensorSpec spec);

} // namespace minixla::detail
