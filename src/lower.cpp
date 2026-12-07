#include "graph.hpp"
#include "loop.hpp"
#include <stdexcept>

namespace minixla {

void Block::emit(std::unique_ptr<const Instruction> step) {
    if (!step) throw std::invalid_argument("empty instruction");
    steps.push_back(std::move(step));
}

void Block::walk(InstructionVisitor& visitor) const {
    for (const auto& step : steps) step->accept(visitor);
}

namespace detail {

void LoopIR::accept(InstructionVisitor& visitor) const {
    for (const auto& buffer : buffers) visitor.visit(buffer);
    root.walk(visitor);
}

void LoopIR::validate() const {
    bool hasOutput = false;
    for (std::size_t i = 0; i < buffers.size(); ++i) {
        if (buffers[i].id != i) throw std::logic_error("invalid buffer order");
        if (!buffers[i].outputNames.empty()) hasOutput = true;
    }
    if (!hasOutput) throw std::logic_error("missing output buffer");
}

BufferId LoweringContext::declareBuffer(TensorSpec spec) {
    const auto id = ir.buffers.size();
    ir.buffers.push_back({id, spec, std::nullopt, std::nullopt, {}});
    return id;
}

void LoweringContext::initialize(BufferId id, const Tensor& value) {
    ir.buffers.at(id).initializer = value;
}

const TensorSpec& LoweringContext::shape(BufferId id) const {
    return ir.buffers.at(id).spec;
}

void Constant::lower(const Buffers&, const Buffers& out, LoweringContext& ctx) const {
    ctx.initialize(out.at(0), data);
}

void LoweringContext::bindInput(BufferId id, const std::string& name) {
    ir.buffers.at(id).inputName = name;
}

void LoweringContext::bindOutput(const std::string& name, BufferId id) {
    ir.buffers.at(id).outputNames.push_back(name);
}

std::size_t LoweringContext::length(BufferId id) const {
    return shape(id).count();
}

LocalId LoweringContext::local() {
    return ir.localCount++;
}

void LoweringContext::emit(std::unique_ptr<const Instruction> step) {
    ir.root.emit(std::move(step));
}

LoopIR LoweringContext::finish() {
    ir.validate();
    return std::move(ir);
}

void Input::lower(const Buffers&, const Buffers& out, LoweringContext& ctx) const {
    // record the name now, bind the actual vector at run time
    ctx.bindInput(out.at(0), name);
}

void Elementwise::lower(const Buffers& args, const Buffers& out, LoweringContext& ctx) const {
    const auto index = ctx.local();
    const auto x = ctx.local();
    const auto y = ctx.local();
    const auto sum = ctx.local();

    // the loop owns these steps. each iter writes one output value
    Block body;
    const Index current{std::nullopt, 0, index};
    // a scalar load always reads slot zero
    body.emit(std::make_unique<Load>(args.at(0), ctx.shape(args[0]).rank() ? current : Index{}, x));
    body.emit(std::make_unique<Load>(args.at(1), ctx.shape(args[1]).rank() ? current : Index{}, y));
    auto op = kind == Kind::Add ? ArithmeticOp::Add : ArithmeticOp::Multiply;
    body.emit(std::make_unique<BinaryOp>(op, x, y, sum));
    body.emit(std::make_unique<Store>(out.at(0), current, sum));
    ctx.emit(std::make_unique<ForLoop>(index, ctx.length(out.at(0)), std::move(body)));
}

void MatMul::lower(const Buffers& args, const Buffers& out, LoweringContext& ctx) const {
    const auto rows = ctx.shape(args[0]).extent(0);
    const auto inner = ctx.shape(args[0]).extent(1);
    const auto cols = ctx.shape(args[1]).extent(1);
    const auto row = ctx.local(), col = ctx.local(), k = ctx.local();
    const auto a = ctx.local(), b = ctx.local(), product = ctx.local(), acc = ctx.local();

    Block dot;
    dot.emit(std::make_unique<Load>(args[0], Index{row, inner, k}, a));
    dot.emit(std::make_unique<Load>(args[1], Index{k, cols, col}, b));
    dot.emit(std::make_unique<BinaryOp>(ArithmeticOp::Multiply, a, b, product));
    dot.emit(std::make_unique<BinaryOp>(ArithmeticOp::Add, acc, product, acc));

    // reset the accumulator for each cell, including empty dot products
    Block cell;
    cell.emit(std::make_unique<Assign>(acc, 0.0f));
    cell.emit(std::make_unique<ForLoop>(k, inner, std::move(dot)));
    cell.emit(std::make_unique<Store>(out[0], Index{row, cols, col}, acc));

    Block rowBody;
    rowBody.emit(std::make_unique<ForLoop>(col, cols, std::move(cell)));
    ctx.emit(std::make_unique<ForLoop>(row, rows, std::move(rowBody)));
}

} // namespace detail

detail::LoopIR Lowerer::lower(const Graph& graph) const {
    GraphVerifier{}.verify(graph);
    detail::LoweringContext ctx;
    // map each (producer, result idx) to one buffer, even for shared uses
    std::vector<detail::Buffers> buffers;
    for (const auto& node : graph.data->nodes) {
        detail::Buffers args;
        for (auto id : node.operands) {
            args.push_back(buffers.at(id.producer).at(id.resultIndex));
        }
        detail::Buffers out;
        for (auto spec : node.results) out.push_back(ctx.declareBuffer(spec));
        node.operation->lower(args, out, ctx);
        buffers.push_back(std::move(out));
    }

    for (const auto& [name, id] : graph.data->outputs) {
        ctx.bindOutput(name, buffers.at(id.producer).at(id.resultIndex));
    }
    return ctx.finish();
}

Program::Program(detail::LoopIR ir)
    : code{std::make_unique<const detail::LoopIR>(std::move(ir))} {}
Program::~Program() = default;
Program::Program(Program&&) noexcept = default;
Program& Program::operator=(Program&&) noexcept = default;

void Program::accept(InstructionVisitor& visitor) const {
    if (!code) throw std::logic_error("empty program");
    code->accept(visitor);
}

Program Compiler::compile(const Graph& graph) const {
    return Program{Lowerer{}.lower(graph)};
}

} // namespace minixla
