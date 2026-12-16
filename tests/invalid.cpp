module minixla;
import :graph;
import :loop;
import invalid;
import <memory>;
import <optional>;
import <utility>;

namespace invalid {
extern "C++" {

// the public builder cannot construct these cases
void dependency(bool cycle) {
    using namespace minixla::detail;
    GraphData graph;
    auto x = graph.append(std::make_unique<Input>("x", minixla::TensorSpec{3}), {});
    auto sum = graph.append(std::make_unique<Add>(), {x, x});
    graph.outputs["sum"] = graph.append(std::make_unique<Add>(), {sum, x});
    graph.nodes[1].operands[0] = cycle ? graph.outputs.at("sum") : ValueId{3};
    graph.verify();
}

void access(bool store) {
    using namespace minixla;
    detail::LoweringContext ctx;
    auto buffer = ctx.declareBuffer({3});
    ctx.bindOutput("out", buffer);
    auto index = ctx.local(), scalar = ctx.local();
    Block body;
    Index offset{std::nullopt, 0, index};
    if (store) {
        body.emit(std::make_unique<Assign>(scalar, 1));
        body.emit(std::make_unique<Store>(buffer, offset, scalar));
    } else {
        body.emit(std::make_unique<Load>(buffer, offset, scalar));
    }
    ctx.emit(std::make_unique<ForLoop>(index, 4, std::move(body)));
    ctx.finish();
}

void local(bool badInitializer) {
    using namespace minixla;
    detail::LoopIR ir;
    ir.buffers.push_back({0, {1}, {}, {}, {"out"}});
    ir.localCount = 1;
    ir.root.emit(std::make_unique<Store>(0, Index{}, 0));
    if (badInitializer) ir.buffers.front().initializer = Tensor{1, 2};
    ir.validate();
}

}
} // namespace invalid
