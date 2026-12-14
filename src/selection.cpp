#include "graph.hpp"
#include "loop.hpp"
#include <limits>

namespace minixla::detail {
namespace {

void initializeRanks(Block& body, LoweringContext& ctx, LocalId row, const Buffers& out) {
    const auto k = ctx.shape(out[0]).extent(1);
    const auto rank = ctx.local(), score = ctx.local(), column = ctx.local();
    const Index slot{row, k, rank};
    // even a real NaN outranks an empty slot by its finite column
    Block init;
    init.emit(std::make_unique<Assign>(score, std::numeric_limits<float>::quiet_NaN()));
    init.emit(std::make_unique<Assign>(column, std::numeric_limits<float>::infinity()));
    init.emit(std::make_unique<Store>(out[0], slot, score));
    init.emit(std::make_unique<Store>(out[1], slot, column));
    body.emit(std::make_unique<ForLoop>(rank, k, std::move(init)));
}

void insertCandidate(Block& body, LoweringContext& ctx, LocalId row, LocalId col,
                     LocalId score, const Buffers& out) {
    const auto k = ctx.shape(out[0]).extent(1);
    const auto rank = ctx.local();
    const Index slot{row, k, rank};
    const RankedPair current{ctx.local(), ctx.local()}, candidate{score, ctx.local()};
    body.emit(std::make_unique<IndexToFloat>(col, candidate.column));

    // each displaced pair competes for the next slot
    Block insert;
    insert.emit(std::make_unique<Load>(out[0], slot, current.score));
    insert.emit(std::make_unique<Load>(out[1], slot, current.column));
    insert.emit(std::make_unique<CompareSwap>(current, candidate));
    insert.emit(std::make_unique<Store>(out[0], slot, current.score));
    insert.emit(std::make_unique<Store>(out[1], slot, current.column));
    body.emit(std::make_unique<ForLoop>(rank, k, std::move(insert)));
}

} // namespace

void TopK::lower(const Buffers& args, const Buffers& out, LoweringContext& ctx) const {
    const auto rows = ctx.shape(args[0]).extent(0), cols = ctx.shape(args[0]).extent(1);
    const auto row = ctx.local(), col = ctx.local(), score = ctx.local();
    Block query, candidate;
    initializeRanks(query, ctx, row, out);
    candidate.emit(std::make_unique<Load>(args[0], Index{row, cols, col}, score));
    insertCandidate(candidate, ctx, row, col, score, out);
    query.emit(std::make_unique<ForLoop>(col, cols, std::move(candidate)));
    ctx.emit(std::make_unique<ForLoop>(row, rows, std::move(query)));
}

} // namespace minixla
