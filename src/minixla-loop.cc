module minixla:loop;
import minixla;
import <cstddef>;
import <memory>;
import <string>;
import <vector>;

namespace minixla::detail {

struct LoopIR {
    std::vector<BufferDecl> buffers;
    Block root;
    std::size_t localCount = 0;

    void validate() const;
    void accept(InstructionVisitor& visitor) const;
};

class LoweringContext {
    LoopIR ir;
public:
    BufferId declareBuffer(TensorSpec spec);
    void initialize(BufferId id, const Tensor& value);
    const TensorSpec& shape(BufferId id) const;
    void bindInput(BufferId id, const std::string& name);
    void bindOutput(const std::string& name, BufferId id);
    std::size_t length(BufferId id) const;
    LocalId local();
    void emit(std::unique_ptr<const Instruction> step);
    LoopIR finish();
};

LocalId emitDot(Block& cell, LoweringContext& ctx, const std::vector<BufferId>& args, LocalId row, LocalId col);
void lowerFusedTopK(const std::vector<BufferId>& args, const std::vector<BufferId>& out,
                    LoweringContext& ctx, std::size_t width);

} // namespace minixla::detail
