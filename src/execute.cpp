#include "bindings.hpp"
#include "loop.hpp"
#include <cmath>
#include <stdexcept>
#include <variant>

namespace minixla {
namespace {

class Buffer {
    Tensor values;
public:
    explicit Buffer(Tensor values) : values{std::move(values)} {}
    float load(std::size_t offset) const { return values[offset]; }
    void store(std::size_t offset, float value) { values[offset] = value; }
    const Tensor& contents() const { return values; }
};

// all mutable storage belongs to this run
class ExecutionContext {
    const detail::LoopIR& ir;
    std::vector<Buffer> buffers;
    using Local = std::variant<std::monostate, std::size_t, float>;
    std::vector<Local> locals;
public:
    ExecutionCounters counters;
    explicit ExecutionContext(const detail::LoopIR& ir) : ir{ir}, locals(ir.localCount) {}

    void bind(const Bindings& inputs) {
        // bind every input before executing the first instruction
        for (const auto& decl : ir.buffers) {
            if (decl.inputName) {
                buffers.emplace_back(detail::bindInput(inputs, *decl.inputName, decl.spec));
            } else if (decl.initializer) {
                buffers.emplace_back(*decl.initializer);
            } else {
                buffers.emplace_back(Tensor::zeros(decl.spec));
            }
        }
    }

    Buffer& buffer(BufferId id) { return buffers.at(id); }
    Local& local(LocalId id) { return locals.at(id); }
    std::size_t index(LocalId id) const { return std::get<std::size_t>(locals.at(id)); }
    std::size_t offset(const Index& expr) const {
        return (expr.row ? index(*expr.row) * expr.stride : 0) +
               (expr.column ? index(*expr.column) : 0);
    }
    float scalar(LocalId id) const { return std::get<float>(locals.at(id)); }

    RunResult finish() const {
        Results outputs;
        // two output names can share a buffer. give each its own values
        for (const auto& decl : ir.buffers) {
            for (const auto& name : decl.outputNames) {
                outputs.emplace(name, buffers.at(decl.id).contents());
            }
        }
        return {std::move(outputs), counters};
    }
};

class LoopInterpreter final : public InstructionVisitor {
    ExecutionContext& ctx;
    explicit LoopInterpreter(ExecutionContext& ctx) : ctx{ctx} {}

    void visit(const BufferDecl&) override {
        // bind already prepared the buffers in declaration order
    }

    void visit(const ForLoop& loop) override {
        for (std::size_t i = 0; i < loop.end; ++i) {
            ctx.local(loop.index) = i;
            loop.body.walk(*this);
        }
    }

    void visit(const Assign& assign) override { ctx.local(assign.target) = assign.value; }

    void visit(const Load& load) override {
        const auto offset = ctx.offset(load.offset);
        ctx.local(load.result) = ctx.buffer(load.source).load(offset);
        ++ctx.counters.loads;
    }

    void visit(const BinaryOp& op) override {
        switch (op.op) {
        case ArithmeticOp::Add:
            ctx.local(op.result) = ctx.scalar(op.lhs) + ctx.scalar(op.rhs);
            ++ctx.counters.additions;
            break;
        case ArithmeticOp::Multiply:
            ctx.local(op.result) = ctx.scalar(op.lhs) * ctx.scalar(op.rhs);
            ++ctx.counters.multiplications;
            break;
        }
    }

    void visit(const IndexToFloat& cast) override {
        ctx.local(cast.result) = static_cast<float>(ctx.index(cast.index));
    }

    void visit(const CompareSwap& op) override {
        const auto a = op.first, b = op.second;
        const float x = ctx.scalar(a.score), y = ctx.scalar(b.score);
        const bool tied = x == y || (std::isnan(x) && std::isnan(y));
        if (y > x || (std::isnan(x) && !std::isnan(y)) ||
            (tied && ctx.scalar(b.column) < ctx.scalar(a.column))) {
            std::swap(ctx.local(a.score), ctx.local(b.score));
            std::swap(ctx.local(a.column), ctx.local(b.column));
        }
    }

    void visit(const Store& store) override {
        ctx.buffer(store.target).store(ctx.offset(store.offset), ctx.scalar(store.value));
        ++ctx.counters.stores;
    }

public:
    static void execute(const detail::LoopIR& ir, ExecutionContext& context) {
        LoopInterpreter interpreter{context};
        ir.accept(interpreter);
    }
};

} // namespace

RunResult Program::run(const Bindings& inputs) const {
    if (!code) throw std::logic_error("empty program");
    ExecutionContext context{*code};
    context.bind(inputs);
    LoopInterpreter::execute(*code, context);
    return context.finish();
}

} // namespace minixla
