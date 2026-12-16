module minixla;
import :loop;
import <cstddef>;
import <optional>;
import <set>;
import <stdexcept>;
import <string>;
import <vector>;

namespace minixla::detail {
namespace {

class LoopVerifier final : public InstructionVisitor {
    const LoopIR& ir;
    std::set<std::string> inputs, outputs;
    std::vector<std::optional<std::size_t>> bounds;
    std::vector<bool> defined;
    std::vector<LocalId> definitions;
    bool reachable = true;
    std::size_t nextBuffer = 0;

    void check(LocalId id) const {
        if (id >= ir.localCount) throw std::logic_error("invalid local t" + std::to_string(id));
    }

    void define(LocalId id) {
        check(id);
        if (bounds[id]) throw std::logic_error("cannot overwrite a loop index");
        if (!defined[id]) definitions.push_back(id);
        defined[id] = true;
    }

    void read(LocalId id) const {
        check(id);
        if (!defined[id]) throw std::logic_error("undefined scalar t" + std::to_string(id));
    }

    std::size_t maximum(std::optional<LocalId> id) const {
        if (!id) return 0;
        check(*id);
        if (!bounds[*id]) throw std::logic_error("index outside its loop");
        return reachable ? *bounds[*id] - 1 : 0;
    }

    void access(BufferId id, const Index& offset) const {
        if (id >= ir.buffers.size()) throw std::logic_error("unknown buffer b" + std::to_string(id));
        const auto size = ir.buffers[id].spec.count();
        const auto row = maximum(offset.row), column = maximum(offset.column);
        // check the largest reachable offset without overflowing row * stride
        if (reachable && (column >= size || (row && offset.stride > (size - 1 - column) / row)))
            throw std::logic_error("out of bounds access to b" + std::to_string(id));
    }

    void visit(const BufferDecl& decl) override {
        if (decl.id != nextBuffer++) throw std::logic_error("invalid buffer order");
        if (decl.initializer && decl.initializer->spec() != decl.spec)
            throw std::logic_error("initializer shape mismatch");
        if (decl.inputName && (decl.initializer || decl.inputName->empty() ||
                               !inputs.insert(*decl.inputName).second))
            throw std::logic_error("invalid input buffer");
        for (const auto& name : decl.outputNames) {
            if (name.empty() || !outputs.insert(name).second)
                throw std::logic_error("invalid output binding");
        }
    }

    void visit(const ForLoop& loop) override {
        check(loop.index);
        if (bounds[loop.index] || defined[loop.index]) throw std::logic_error("reused loop index");
        if (loop.tile) {
            const auto [block, lane, width] = *loop.tile;
            check(block);
            check(lane);
            if (!width || width > loop.end || !bounds[block] ||
                *bounds[block] != 1 + (loop.end - 1) / width ||
                lane == loop.index || bounds[lane] || defined[lane])
                throw std::logic_error("invalid tiled loop");
            bounds[lane] = width;
        }
        bounds[loop.index] = loop.end;
        const bool outer = reachable;
        reachable = outer && loop.end != 0;
        const auto before = definitions.size();
        loop.body.walk(*this);
        // an accumulator defined outside the loop stays visible after it
        while (definitions.size() > before) {
            defined[definitions.back()] = false;
            definitions.pop_back();
        }
        reachable = outer;
        bounds[loop.index].reset();
        if (loop.tile) bounds[loop.tile->lane].reset();
    }

    void visit(const Load& load) override {
        access(load.source, load.offset);
        define(load.result);
    }

    void visit(const Store& store) override {
        access(store.target, store.offset);
        const auto& buffer = ir.buffers[store.target];
        if (buffer.inputName || buffer.initializer) throw std::logic_error("store to read-only buffer");
        read(store.value);
    }

    void visit(const IndexToFloat& cast) override {
        if (maximum(cast.index) > (1u << 24)) throw std::logic_error("inexact float index");
        define(cast.result);
    }

    void visit(const CompareSwap& op) override {
        const std::set<LocalId> ids{op.first.score, op.first.column, op.second.score, op.second.column};
        if (ids.size() != 4) throw std::logic_error("overlapping compare-swap operands");
        for (auto id : ids) read(id);
    }

    void visit(const Assign& assign) override { define(assign.target); }

    void visit(const BinaryOp& op) override {
        read(op.lhs);
        read(op.rhs);
        define(op.result);
    }

public:
    explicit LoopVerifier(const LoopIR& ir) : ir{ir}, bounds(ir.localCount), defined(ir.localCount) {}

    void verify() {
        ir.accept(*this);
        if (outputs.empty()) throw std::logic_error("missing output buffer");
    }
};

} // namespace

void LoopIR::validate() const {
    LoopVerifier{*this}.verify();
}

} // namespace minixla::detail
