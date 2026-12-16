export module minixla:ir;
import minixla.tensor;
import <cstddef>;
export import <memory>;
export import <optional>;
import <string>;
import <utility>;
import <vector>;

export namespace minixla {

using BufferId = std::size_t;
using LocalId = std::size_t;

struct BufferDecl {
    BufferId id;
    TensorSpec spec;
    std::optional<Tensor> initializer;
    std::optional<std::string> inputName;
    // a result can be returned under several names
    std::vector<std::string> outputNames;
};

struct ForLoop;
struct Load;
struct BinaryOp;
struct Store;
struct Assign;
struct IndexToFloat;
struct CompareSwap;

struct InstructionVisitor {
    virtual ~InstructionVisitor() = default;
    virtual void visit(const BufferDecl&) = 0;
    virtual void visit(const ForLoop&) = 0;
    virtual void visit(const Load&) = 0;
    virtual void visit(const BinaryOp&) = 0;
    virtual void visit(const Assign&) = 0;
    virtual void visit(const Store&) = 0;
    virtual void visit(const IndexToFloat&) = 0;
    virtual void visit(const CompareSwap&) = 0;
};

struct Instruction {
    virtual ~Instruction() = default;
    virtual void accept(InstructionVisitor& visitor) const = 0;
};

class Block {
    std::vector<std::unique_ptr<const Instruction>> steps;
public:
    void emit(std::unique_ptr<const Instruction> step);
    void walk(InstructionVisitor& visitor) const;
};

// a tiled loop visits one block of global indices. lane starts at zero in each block
struct Tile {
    LocalId block, lane;
    std::size_t width;
};

struct ForLoop final : Instruction {
    LocalId index;
    std::size_t end;
    Block body;
    std::optional<Tile> tile;

    ForLoop(LocalId index, std::size_t end, Block body, std::optional<Tile> tile = {})
        : index{index}, end{end}, body{std::move(body)}, tile{tile} {}
    void accept(InstructionVisitor& visitor) const override { visitor.visit(*this); }
};

// row-major offset: row * stride + column. absent terms contribute zero
struct Index {
    std::optional<LocalId> row;
    std::size_t stride = 0;
    std::optional<LocalId> column;
};

struct Assign final : Instruction {
    LocalId target;
    float value;
    Assign(LocalId target, float value) : target{target}, value{value} {}
    void accept(InstructionVisitor& visitor) const override { visitor.visit(*this); }
};

struct IndexToFloat final : Instruction {
    LocalId index, result;
    IndexToFloat(LocalId index, LocalId result) : index{index}, result{result} {}
    void accept(InstructionVisitor& visitor) const override { visitor.visit(*this); }
};

struct RankedPair {
    LocalId score, column;
};

// keep the higher score first, then the lower column. NaNs sort last
struct CompareSwap final : Instruction {
    RankedPair first, second;
    CompareSwap(RankedPair first, RankedPair second) : first{first}, second{second} {}
    void accept(InstructionVisitor& visitor) const override { visitor.visit(*this); }
};

struct Load final : Instruction {
    BufferId source;
    Index offset;
    LocalId result;

    Load(BufferId source, Index offset, LocalId result)
        : source{source}, offset{offset}, result{result} {}
    void accept(InstructionVisitor& visitor) const override { visitor.visit(*this); }
};

enum class ArithmeticOp { Add, Multiply };

struct BinaryOp final : Instruction {
    ArithmeticOp op;
    LocalId lhs, rhs, result;

    BinaryOp(ArithmeticOp op, LocalId lhs, LocalId rhs, LocalId result)
        : op{op}, lhs{lhs}, rhs{rhs}, result{result} {}
    void accept(InstructionVisitor& visitor) const override { visitor.visit(*this); }
};

struct Store final : Instruction {
    BufferId target;
    Index offset;
    LocalId value;

    Store(BufferId target, Index offset, LocalId value)
        : target{target}, offset{offset}, value{value} {}
    void accept(InstructionVisitor& visitor) const override { visitor.visit(*this); }
};

} // namespace minixla
