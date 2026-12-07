#pragma once

#include <minixla/minixla.hpp>
#include <span>
#include <functional>
#include <utility>

namespace minixla::detail {

class LoweringContext;
using Buffers = std::vector<std::size_t>;

struct GraphKey {};
using Specs = std::vector<TensorSpec>;

using Tensors = std::vector<Tensor>;
using Arguments = std::vector<std::reference_wrapper<const Tensor>>;

struct Operation {
    virtual Tensors evaluate(const Arguments& args, const Bindings& inputs) const = 0;
    virtual void lower(const Buffers& args, const Buffers& out, LoweringContext& ctx) const = 0;
    virtual ~Operation() = default;
    virtual Specs infer(std::span<const TensorSpec> inputs) const = 0;
};

struct Input final : Operation {
    std::string name;
    TensorSpec spec;

    Input(std::string name, TensorSpec spec) : name{std::move(name)}, spec{spec} {}
    Tensors evaluate(const Arguments& args, const Bindings& inputs) const override;
    void lower(const Buffers& args, const Buffers& out, LoweringContext& ctx) const override;
    Specs infer(std::span<const TensorSpec> inputs) const override;
};

struct Constant final : Operation {
    Tensor data;
    explicit Constant(Tensor value) : data{std::move(value)} {}
    Specs infer(std::span<const TensorSpec>) const override { return {data.spec()}; }
    Tensors evaluate(const Arguments&, const Bindings&) const override { return {data}; }
    void lower(const Buffers&, const Buffers&, LoweringContext&) const override;
};

struct Elementwise : Operation {
    enum class Kind { Add, Multiply };
    const Kind kind;
    explicit Elementwise(Kind kind) : kind{kind} {}
    Tensors evaluate(const Arguments& args, const Bindings&) const override;
    void lower(const Buffers& args, const Buffers& out, LoweringContext& ctx) const override;
    Specs infer(std::span<const TensorSpec> inputs) const override;
};

struct Add final : Elementwise { Add() : Elementwise{Kind::Add} {} };
struct Multiply final : Elementwise { Multiply() : Elementwise{Kind::Multiply} {} };

struct MatMul final : Operation {
    Tensors evaluate(const Arguments& args, const Bindings& inputs) const override;
    void lower(const Buffers& args, const Buffers& out, LoweringContext& ctx) const override;
    Specs infer(std::span<const TensorSpec> inputs) const override;
};

struct Node {
    std::unique_ptr<const Operation> operation;
    std::vector<ValueId> operands;
    Specs results;
};

struct GraphData {
    // append order is topological since handles only refer to earlier nodes
    std::vector<Node> nodes;
    std::map<std::string, ValueId> outputs;

    Specs operandSpecs(const Node& node, std::size_t limit) const;
    ValueId append(std::unique_ptr<Operation> op, std::vector<ValueId> operands);
};

} // namespace minixla::detail

namespace minixla {
class Lowerer {
public:
    detail::LoopIR lower(const Graph& graph) const;
};
}
