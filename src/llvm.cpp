module minixla.llvm;
import minixla;
import <bit>;
import <cstddef>;
import <cstdint>;
import <iomanip>;
import <locale>;
import <set>;
import <sstream>;
import <string>;
import <utility>;
import <vector>;

namespace minixla {
namespace {

class LLVMEmitter final : public InstructionVisitor {
    std::ostringstream body;
    std::vector<LLVMBuffer> buffers;
    std::set<LocalId> scalars;
    std::size_t next = 0;

    std::string temporary() { return "%v" + std::to_string(next++); }

    std::string scalar(LocalId id) {
        scalars.insert(id);
        return "%t" + std::to_string(id);
    }

    std::string read(LocalId id) {
        auto value = temporary();
        body << "  " << value << " = load float, ptr " << scalar(id) << '\n';
        return value;
    }

    void write(LocalId id, const std::string& value) {
        body << "  store float " << value << ", ptr " << scalar(id) << '\n';
    }

    void initialize(const std::string& address, float value) {
        // preserve signed zero and nan payloads without decimal conversion
        body << "  store i32 " << std::bit_cast<std::uint32_t>(value)
             << ", ptr " << address << ", align 4\n";
    }

    std::string element(BufferId id, const std::string& offset) {
        auto ptr = temporary();
        body << "  " << ptr << " = getelementptr float, ptr %b" << id << ", i64 " << offset << '\n';
        return ptr;
    }

    std::string address(BufferId id, const Index& index) {
        std::string offset = "0";
        if (index.row) {
            offset = temporary();
            body << "  " << offset << " = mul i64 %i" << *index.row << ", " << index.stride << '\n';
        }
        if (index.column) {
            auto column = "%i" + std::to_string(*index.column);
            if (index.row) {
                auto sum = temporary();
                body << "  " << sum << " = add i64 " << offset << ", " << column << '\n';
                offset = sum;
            } else offset = column;
        }
        return element(id, offset);
    }

    void visit(const BufferDecl& buffer) override {
        buffers.push_back({buffer.spec, buffer.inputName, buffer.outputNames});
        const auto id = buffer.id;
        auto slot = temporary();
        body << "  " << slot << " = getelementptr ptr, ptr %buffers, i64 " << id << '\n'
             << "  %b" << id << " = load ptr, ptr " << slot << '\n';
        if (buffer.initializer) {
            for (std::size_t i = 0; i < buffer.spec.count(); ++i)
                initialize(element(id, std::to_string(i)), (*buffer.initializer)[i]);
        }
    }

    void visit(const ForLoop& loop) override {
        const auto i = loop.index;
        std::string begin = "0", end = std::to_string(loop.end);
        if (loop.tile) {
            const auto width = std::to_string(loop.tile->width);
            begin = binary("mul i64", "%i" + std::to_string(loop.tile->block), width);
            auto limit = binary("add i64", begin, width);
            auto partial = binary("icmp ult i64", end, limit);
            auto clipped = temporary();
            body << "  " << clipped << " = select i1 " << partial << ", i64 " << end
                 << ", i64 " << limit << '\n';
            end = clipped;
        }
        // explicit entry and latch blocks keep phi predecessors stable under nesting
        body << "  br label %start" << i << "\nstart" << i << ":\n"
             << "  br label %test" << i << "\ntest" << i << ":\n"
             << "  %i" << i << " = phi i64 [ " << begin << ", %start" << i
             << " ], [ %next" << i << ", %latch" << i << " ]\n"
             << "  %more" << i << " = icmp ult i64 %i" << i << ", " << end << '\n'
             << "  br i1 %more" << i << ", label %body" << i << ", label %end" << i << '\n'
             << "body" << i << ":\n";
        if (loop.tile)
            body << "  %i" << loop.tile->lane << " = sub i64 %i" << i << ", " << begin << '\n';
        loop.body.walk(*this);
        body << "  br label %latch" << i << "\nlatch" << i << ":\n"
             << "  %next" << i << " = add i64 %i" << i << ", 1\n"
             << "  br label %test" << i << "\nend" << i << ":\n";
    }

    void visit(const Assign& assign) override {
        initialize(scalar(assign.target), assign.value);
    }

    void visit(const Load& load) override {
        auto ptr = address(load.source, load.offset);
        auto value = temporary();
        body << "  " << value << " = load float, ptr " << ptr << '\n';
        write(load.result, value);
    }

    void visit(const BinaryOp& op) override {
        auto lhs = read(op.lhs), rhs = read(op.rhs);
        auto value = temporary();
        body << "  " << value << " = " << (op.op == ArithmeticOp::Add ? "fadd" : "fmul")
             << " float " << lhs << ", " << rhs << '\n';
        write(op.result, value);
    }

    void visit(const IndexToFloat& cast) override {
        auto value = temporary();
        body << "  " << value << " = uitofp i64 %i" << cast.index << " to float\n";
        write(cast.result, value);
    }

    std::string binary(const char* op, const std::string& x, const std::string& y) {
        auto value = temporary();
        body << "  " << value << " = " << op << ' ' << x << ", " << y << '\n';
        return value;
    }

    void visit(const CompareSwap& op) override {
        const auto a = op.first, b = op.second;
        const auto x = read(a.score), y = read(b.score);
        const auto i = read(a.column), j = read(b.column);
        const auto nanX = binary("fcmp uno float", x, x);
        const auto nanY = binary("fcmp uno float", y, y);
        const auto tied = binary("or i1", binary("fcmp oeq float", x, y), binary("and i1", nanX, nanY));
        const auto better = binary("or i1", binary("fcmp ogt float", y, x),
                                   binary("and i1", nanX, binary("fcmp ord float", y, y)));
        const auto swap = binary("or i1", better, binary("and i1", tied, binary("fcmp olt float", j, i)));
        auto select = [&](LocalId target, const std::string& yes, const std::string& no) {
            auto value = temporary();
            body << "  " << value << " = select i1 " << swap << ", float " << yes << ", float " << no << '\n';
            write(target, value);
        };
        select(a.score, y, x);
        select(a.column, j, i);
        select(b.score, x, y);
        select(b.column, i, j);
    }

    void visit(const Store& store) override {
        auto ptr = address(store.target, store.offset);
        auto value = read(store.value);
        body << "  store float " << value << ", ptr " << ptr << '\n';
    }

public:
    LLVMModule emit(const Program& program) {
        body.imbue(std::locale::classic());
        program.accept(*this);
        std::ostringstream out;
        out.imbue(std::locale::classic());
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            const auto& buffer = buffers[i];
            out << "; b" << i << " " << buffer.spec.describe();
            if (buffer.inputName) out << " input " << std::quoted(label(*buffer.inputName));
            for (const auto& name : buffer.outputNames) out << " output " << std::quoted(label(name));
            out << '\n';
        }
        out << "define void @minixla_run(ptr %buffers) {\nentry:\n";
        for (auto id : scalars) out << "  %t" << id << " = alloca float\n";
        out << body.str() << "  ret void\n}\n";
        return {out.str(), std::move(buffers)};
    }

private:
    static std::string label(std::string name) {
        // a binding name must never terminate an ir comment
        for (char& c : name) if (static_cast<unsigned char>(c) < 32) c = '?';
        return name;
    }
};

} // namespace

LLVMModule emitLLVM(const Program& program) {
    return LLVMEmitter{}.emit(program);
}

} // namespace minixla
