module minixla;
import :graph;
import <cstddef>;
import <iomanip>;
import <limits>;
import <ostream>;
import <sstream>;
import <string>;

namespace minixla {
namespace {

void literal(std::ostream& out, const Tensor& tensor) {
    out << '[';
    for (std::size_t i = 0; i < tensor.size(); ++i) {
        if (i) out << ", ";
        out << tensor[i];
    }
    out << ']';
}

void value(std::ostream& out, detail::ValueId id) {
    out << '%' << id.producer;
    if (id.resultIndex) out << '.' << id.resultIndex;
}

class LoopPrinter final : public InstructionVisitor {
    std::ostringstream out;
    std::size_t depth = 0;

    std::ostream& line() { return out << std::string(depth * 2, ' '); }

    void address(BufferId id, const Index& offset) {
        out << 'b' << id << '[';
        if (offset.row) out << 'i' << *offset.row << " * " << offset.stride;
        if (offset.row && offset.column) out << " + ";
        if (offset.column) out << 'i' << *offset.column;
        if (!offset.row && !offset.column) out << '0';
        out << ']';
    }

    void visit(const BufferDecl& buffer) override {
        line() << "buffer b" << buffer.id << ' ' << buffer.spec.describe();
        if (buffer.inputName) out << " input " << std::quoted(*buffer.inputName);
        if (buffer.initializer) {
            out << " constant ";
            literal(out, *buffer.initializer);
        }
        for (const auto& name : buffer.outputNames) out << " output " << std::quoted(name);
        out << '\n';
    }

    void visit(const ForLoop& loop) override {
        if (loop.tile) {
            const auto [block, lane, width] = *loop.tile;
            line() << "for i" << loop.index << " in block i" << block << " of width " << width
                   << " clipped to " << loop.end << " {\n";
            ++depth;
            line() << "i" << lane << " = i" << loop.index << " - i" << block << " * " << width << '\n';
        } else {
            line() << "for i" << loop.index << " in [0, " << loop.end << ") {\n";
            ++depth;
        }
        loop.body.walk(*this);
        --depth;
        line() << "}\n";
    }

    void visit(const Assign& assign) override {
        line() << 't' << assign.target << " = " << assign.value << '\n';
    }

    void visit(const Load& load) override {
        line() << 't' << load.result << " = load ";
        address(load.source, load.offset);
        out << '\n';
    }

    void visit(const BinaryOp& op) override {
        line() << 't' << op.result << " = t" << op.lhs
               << (op.op == ArithmeticOp::Add ? " + " : " * ") << 't' << op.rhs << '\n';
    }

    void visit(const IndexToFloat& cast) override {
        line() << 't' << cast.result << " = float(i" << cast.index << ")\n";
    }

    void visit(const CompareSwap& op) override {
        line() << "compare_swap (t" << op.first.score << ", t" << op.first.column << "), (t"
               << op.second.score << ", t" << op.second.column << ") score desc, NaNs last, column asc\n";
    }

    void visit(const Store& store) override {
        line() << "store t" << store.value << " -> ";
        address(store.target, store.offset);
        out << '\n';
    }
public:
    std::string print(const Program& program) {
        out << std::setprecision(std::numeric_limits<float>::max_digits10);
        program.accept(*this);
        return out.str();
    }
};

} // namespace

std::string printGraph(const Graph& graph) {
    GraphVerifier{}.verify(graph);
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (std::size_t i = 0; i < graph.data->nodes.size(); ++i) {
        const auto& node = graph.data->nodes[i];
        for (std::size_t slot = 0; slot < node.results.size(); ++slot) {
            if (slot) out << ", ";
            value(out, {i, slot});
        }
        out << " = ";
        node.operation->print(out);
        for (auto id : node.operands) {
            out << ' ';
            value(out, id);
        }
        for (const auto& spec : node.results) out << " : " << spec.describe();
        out << '\n';
    }
    for (const auto& [name, id] : graph.data->outputs) {
        out << "output " << std::quoted(name) << " = ";
        value(out, id);
        out << '\n';
    }
    return out.str();
}

void detail::Input::print(std::ostream& out) const { out << "input " << std::quoted(name); }
void detail::Constant::print(std::ostream& out) const {
    out << "constant ";
    literal(out, data);
}
void detail::Add::print(std::ostream& out) const { out << "add"; }
void detail::Multiply::print(std::ostream& out) const { out << "multiply"; }
void detail::MatMul::print(std::ostream& out) const { out << "matmul"; }

void detail::TopK::print(std::ostream& out) const { out << "topk k=" << k << " (scores, indices)"; }

std::string printLoopIR(const Program& program) {
    return LoopPrinter{}.print(program);
}

std::string MemoryUsage::format() const {
    std::ostringstream out;
    out << "bytes: inputs " << inputBytes << ", outputs " << outputBytes << ", constants "
        << constantBytes << ", scratch " << scratchBytes() << " (buffers " << temporaryBytes
        << " + locals " << localBytes << "), result copies " << resultBytes;
    return out.str();
}

std::string ExecutionCounters::format() const {
    std::ostringstream out;
    out << loads << " loads, " << additions << " additions, " << multiplications
        << " multiplications, " << stores << " stores";
    return out.str();
}

} // namespace minixla
