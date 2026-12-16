module minixla;
import :graph;
import :loop;
import <cstddef>;
import <memory>;
import <optional>;
import <stdexcept>;
import <string>;
import <utility>;
import <vector>;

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

LocalId emitDot(Block& cell, LoweringContext& ctx, const Buffers& args, LocalId row, LocalId col) {
    const auto inner = ctx.shape(args[0]).extent(1);
    const auto cols = ctx.shape(args[1]).extent(1);
    const auto k = ctx.local();
    const auto a = ctx.local(), b = ctx.local(), product = ctx.local(), acc = ctx.local();

    Block dot;
    dot.emit(std::make_unique<Load>(args[0], Index{row, inner, k}, a));
    dot.emit(std::make_unique<Load>(args[1], Index{k, cols, col}, b));
    dot.emit(std::make_unique<BinaryOp>(ArithmeticOp::Multiply, a, b, product));
    dot.emit(std::make_unique<BinaryOp>(ArithmeticOp::Add, acc, product, acc));

    // reset the accumulator for each cell, including empty dot products
    cell.emit(std::make_unique<Assign>(acc, 0.0f));
    cell.emit(std::make_unique<ForLoop>(k, inner, std::move(dot)));
    return acc;
}

void MatMul::lower(const Buffers& args, const Buffers& out, LoweringContext& ctx) const {
    const auto rows = ctx.shape(args[0]).extent(0), cols = ctx.shape(args[1]).extent(1);
    const auto row = ctx.local(), col = ctx.local();
    Block cell;
    auto acc = emitDot(cell, ctx, args, row, col);
    cell.emit(std::make_unique<Store>(out[0], Index{row, cols, col}, acc));

    Block rowBody;
    rowBody.emit(std::make_unique<ForLoop>(col, cols, std::move(cell)));
    ctx.emit(std::make_unique<ForLoop>(row, rows, std::move(rowBody)));
}

// decide before allocating buffers. named outputs count as uses too
static std::vector<bool> fusedProducts(const GraphData& graph) {
    std::vector<std::size_t> uses(graph.nodes.size());
    for (const auto& node : graph.nodes)
        for (auto id : node.operands) ++uses[id.producer];
    for (const auto& [name, id] : graph.outputs) ++uses[id.producer];

    std::vector<bool> fused(graph.nodes.size());
    for (const auto& node : graph.nodes) {
        if (node.operation->kindOf() != OpKind::TopK) continue;
        const auto source = node.operands.front().producer;
        fused[source] = uses[source] == 1 && graph.nodes[source].operation->kindOf() == OpKind::MatMul;
    }
    return fused;
}

} // namespace detail

detail::LoopIR Lowerer::lower(const Graph& graph, CompileOptions options, CompilationReport& report) const {
    GraphVerifier{}.verify(graph);
    detail::LoweringContext ctx;
    const auto& nodes = graph.data->nodes;
    const auto fused = options.fuseMatmulTopK ? detail::fusedProducts(*graph.data)
                                             : std::vector<bool>(nodes.size());
    std::vector<detail::Buffers> buffers(nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (fused[i]) continue;
        const auto& node = nodes[i];
        const bool topK = node.operation->kindOf() == detail::OpKind::TopK;
        if (topK) ++report.topKCount;
        const bool combine = topK && fused[node.operands.front().producer];
        const auto& source = combine ? nodes[node.operands.front().producer] : node;
        detail::Buffers args;
        for (auto id : source.operands)
            args.push_back(buffers.at(id.producer).at(id.resultIndex));
        auto& out = buffers[i];
        for (auto spec : node.results) out.push_back(ctx.declareBuffer(spec));
        if (combine) {
            detail::lowerFusedTopK(args, out, ctx, options.blockSize);
            ++report.fusedTopK;
        } else {
            node.operation->lower(args, out, ctx);
        }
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



} // namespace minixla
