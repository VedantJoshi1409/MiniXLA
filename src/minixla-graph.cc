module minixla:graph;
import minixla;
import <cstddef>;
import <functional>;
import <iosfwd>;
import <map>;
import <memory>;
import <span>;
import <string>;
import <utility>;
import <vector>;

namespace minixla::detail {

struct ValueId;
struct LoopIR;
class LoweringContext;
using Buffers = std::vector<std::size_t>;

struct GraphKey {};
using Specs = std::vector<TensorSpec>;

using Tensors = std::vector<Tensor>;
using Arguments = std::vector<std::reference_wrapper<const Tensor>>;

enum class OpKind { Input, Constant, Add, Multiply, MatMul, TopK };

struct Operation {
    virtual void print(std::ostream& out) const = 0;
    virtual OpKind kindOf() const = 0;
    virtual std::unique_ptr<Operation> clone() const = 0;
    virtual Tensors evaluate(const Arguments& args, const Bindings& inputs) const = 0;
    virtual void lower(const Buffers& args, const Buffers& out, LoweringContext& ctx) const = 0;
    virtual ~Operation() = default;
    virtual Specs infer(std::span<const TensorSpec> inputs) const = 0;
};

struct Input final : Operation {
    void print(std::ostream& out) const override;
    OpKind kindOf() const override { return OpKind::Input; }
    std::unique_ptr<Operation> clone() const override { return std::make_unique<Input>(*this); }
    std::string name;
    TensorSpec spec;

    Input(std::string name, TensorSpec spec) : name{std::move(name)}, spec{spec} {}
    Tensors evaluate(const Arguments& args, const Bindings& inputs) const override;
    void lower(const Buffers& args, const Buffers& out, LoweringContext& ctx) const override;
    Specs infer(std::span<const TensorSpec> inputs) const override;
};

struct Constant final : Operation {
    void print(std::ostream& out) const override;
    OpKind kindOf() const override { return OpKind::Constant; }
    std::unique_ptr<Operation> clone() const override { return std::make_unique<Constant>(*this); }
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

struct Add final : Elementwise {
    Add() : Elementwise{Kind::Add} {}
    void print(std::ostream& out) const override;
    OpKind kindOf() const override { return OpKind::Add; }
    std::unique_ptr<Operation> clone() const override { return std::make_unique<Add>(*this); }
};
struct Multiply final : Elementwise {
    Multiply() : Elementwise{Kind::Multiply} {}
    void print(std::ostream& out) const override;
    OpKind kindOf() const override { return OpKind::Multiply; }
    std::unique_ptr<Operation> clone() const override { return std::make_unique<Multiply>(*this); }
};

struct MatMul final : Operation {
    void print(std::ostream& out) const override;
    OpKind kindOf() const override { return OpKind::MatMul; }
    std::unique_ptr<Operation> clone() const override { return std::make_unique<MatMul>(*this); }
    Tensors evaluate(const Arguments& args, const Bindings& inputs) const override;
    void lower(const Buffers& args, const Buffers& out, LoweringContext& ctx) const override;
    Specs infer(std::span<const TensorSpec> inputs) const override;
};

inline constexpr std::size_t maxColumns = (1u << 24) + 1;

struct TopK final : Operation {
    const std::size_t k;
    explicit TopK(std::size_t k) : k{k} {}
    void print(std::ostream& out) const override;
    OpKind kindOf() const override { return OpKind::TopK; }
    std::unique_ptr<Operation> clone() const override { return std::make_unique<TopK>(*this); }
    Tensors evaluate(const Arguments& args, const Bindings&) const override;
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

    void verify() const;
    Specs operandSpecs(const Node& node, std::size_t limit) const;
    ValueId append(std::unique_ptr<Operation> op, std::vector<ValueId> operands);
};

} // namespace minixla::detail

namespace minixla {
class Lowerer {
public:
    detail::LoopIR lower(const Graph& graph, CompileOptions options, CompilationReport& report) const;
};
}
