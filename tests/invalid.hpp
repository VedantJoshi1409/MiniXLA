#pragma once

#include "../src/graph.hpp"
#include "../src/loop.hpp"

namespace invalid {

// the public builder cannot construct these cases
inline void dependency(bool cycle) {
    using namespace minixla::detail;
    GraphData graph;
    auto x = graph.append(std::make_unique<Input>("x", minixla::TensorSpec{3}), {});
    auto sum = graph.append(std::make_unique<Add>(), {x, x});
    graph.outputs["sum"] = graph.append(std::make_unique<Add>(), {sum, x});
    graph.nodes[1].operands[0] = cycle ? graph.outputs.at("sum") : ValueId{3};
    graph.verify();
}

inline void access(bool store) {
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

} // namespace invalid
