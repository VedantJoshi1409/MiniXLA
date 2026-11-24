#pragma once

#include <minixla/minixla.hpp>
#include <span>
#include <utility>

namespace minixla::detail {

const Tensor& bindInput(const Bindings& inputs, const std::string& name, TensorSpec spec);

struct GraphKey {};
using Specs = std::vector<TensorSpec>;

struct Operation {
    virtual ~Operation() = default;
    virtual Specs infer(std::span<const TensorSpec> inputs) const = 0;
};

struct Input final : Operation {
    std::string name;
    TensorSpec spec;

    Input(std::string name, TensorSpec spec) : name{std::move(name)}, spec{spec} {}
    Specs infer(std::span<const TensorSpec> inputs) const override;
};

struct Add final : Operation {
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
