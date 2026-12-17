module demo;
import minixla;
import <cstddef>;
import <exception>;
import <iomanip>;
import <sstream>;
import <stdexcept>;
import <string>;
import <vector>;

namespace demo {
using namespace minixla;
namespace {
using std::string;
using std::to_string;
using Lines = std::vector<string>;

string pad(string text, std::size_t width) {
    if (text.size() < width) text.append(width - text.size(), ' ');
    return text;
}

Lines excerpt(const string& ir, const string& marker, std::size_t count = 1) {
    std::istringstream input{ir};
    Lines lines;
    for (string line; std::getline(input, line); ) {
        if (lines.empty() && line.find(marker) == string::npos) continue;
        lines.push_back(line);
        if (lines.size() == count) return lines;
    }
    throw std::runtime_error("Missing IR excerpt for " + marker);
}

string line(const string& ir, const string& marker) {
    return excerpt(ir, marker).front();
}

string side(const Lines& left, std::size_t width, const Lines& right, int indent = 0) {
    string result;
    for (std::size_t i = 0; i < left.size() || i < right.size(); ++i) {
        string row = i < left.size() ? string(indent, ' ') + left[i] : "";
        if (i < right.size() && !right[i].empty()) row = pad(row, width) + right[i];
        result += row + '\n';
    }
    return result;
}

string values(const Tensor& t, int row = -1, bool spaces = false) {
    std::ostringstream out;
    if (!t.spec().rank()) {
        out << t[0];
        return out.str();
    }
    auto count = row < 0 ? t.size() : t.spec().extent(1);
    auto start = row < 0 ? 0 : row * count;
    out << '[';
    for (std::size_t i = 0; i < count; ++i) {
        if (i) out << (spaces ? ", " : ",");
        out << t[start + i];
    }
    return out.str() + "]";
}

string table(const Sample& run, const string& name, int width, int row = -1,
             const Results* before = nullptr, bool spaces = false) {
    string result = pad(values(run.expected.at(name), row, spaces), width)
                  + pad(values(run.reference.at(name), row, spaces), width);
    if (before) result += pad(values(before->at(name), row), width);
    return result + values(run.compiled.at(name), row, spaces) + "\n";
}

string answer(const Sample& run, const string& name) {
    return "Expected " + values(run.expected.at(name)) + "       Compiled " +
           values(run.compiled.at(name));
}

Lines wrappedTopK(const string& ir) {
    auto top = line(ir, "topk k=2");
    auto split = top.find(" %", top.find("topk"));
    if (split == string::npos) throw std::runtime_error("Missing TopK operand");
    return {top.substr(0, split), "          " + top.substr(split)};
}

string scoreBuffer(const Observation& plan) {
    // in this two-output fixture the only unnamed temporary holds scores
    std::istringstream input{plan.report.loweredIR};
    string buffer;
    for (string row; std::getline(input, row) && row.starts_with("buffer "); ) {
        if (row.find(" input ") != string::npos || row.find(" output ") != string::npos ||
            row.find(" constant ") != string::npos) continue;
        if (!buffer.empty()) throw std::runtime_error("More than one temporary: " + row);
        buffer = row.substr(7);
    }
    if (buffer.empty()) throw std::runtime_error("Missing score buffer");
    return buffer;
}

string commas(std::size_t n) {
    auto text = to_string(n);
    for (int i = int(text.size()) - 3; i > 0; i -= 3) text.insert(i, ",");
    return text;
}

string bytes(std::size_t size) { return commas(size) + " B"; }

string shape(const string& ir, const string& op) {
    auto entry = line(ir, op);
    return entry.substr(entry.rfind(" : ") + 3);
}

string cell(const Tensor& matrix, int row, int width) {
    std::ostringstream out;
    out << '[' << std::setw(width) << matrix[2 * row] << " " << std::setw(width)
        << matrix[2 * row + 1] << ']';
    return out.str();
}

string product(const Sample& run, int row, int width, int gap) {
    return pad(cell(run.expected.at("Y"), row, width), gap) +
           pad(cell(run.reference.at("Y"), row, width), gap) +
           cell(run.compiled.at("Y"), row, width) + "\n";
}

} // namespace

const Sample& Presentation::run(int n, int call) const {
    return plan(n).runs.at(call);
}

std::string Presentation::screen(int page) {
    if (page <= 7) return graphs(page);
    if (page <= 13) return loops(page);
    if (page <= 20) return optimizations(page);
    if (page <= 25) return clients(page);
    if (page <= 31) return fusion(page);
    if (page == 32) return llvm();
    return finish();
}

std::string Presentation::graphs(int page) {
    std::ostringstream out;
    switch (page) {
    case 1:
        return R"(MiniXLA

How do we turn a line of math into a program?

    x = [1, 2, 3]        y = [4, 5, 6]

    sum = x + y          Expected answer = [5, 7, 9]


    What the client asks for          What the computer has to do

          x       y                   for each position i
           \     /                        read x[i]
             add                          read y[i]
              |                           add the two numbers
             sum                          write sum[i]


The client gives the calculation. MiniXLA generates the loops.

We can check the answer twice by evaluating the original graph
and by executing the generated program.
)";
    case 2:
        out << need({1, 2},
                    "[1, 2]\nWhat code does a client actually write?\n");
        out << R"(
    import minixla;

    const auto x = builder.input("x", {3});
    const auto y = builder.input("y", {3});
    const auto sum = builder.add(x, y);
    const auto graph = builder.build({{"sum", sum}});

Tensor IR                                  Graph
)"
            << side(excerpt(plan(2).report.originalIR, "%0", 4), 43,
                    {"x [3]   y [3]", "   \\     /", "     add", "      |", "     sum"})
            << "$ ./build/vector_add\n" << checks[1].client
            << "\n[1] Separate client exited successfully (0).  [2] Graph has the named sum.\n";
        break;
    case 3: {
        out << need({3, 4, 13, 28},
                    "[3, 4]\nWhat does the compiler know before we give input?\n");
        const auto& ir = plan(4).report.originalIR;
        out << R"(
Tensor IR                                   Graph
)"
            << side(excerpt(plan(3).report.originalIR, "%0", 3), 44,
                    {"3        -> s", "[4, 5]   -> v", "[[6, 7]] -> m"})
            << R"(
Try to fill a 2 x 2 matrix with just [1, 2].
Expected   data size differs from shape [2,2]
)"
            << "Received   " << checks[3].received.back() << '\n'
            << R"(
x is a vector of length 2. A scalar is only one number.

Expression            Expected shape       Inferred shape
)"
            << "x + x, x * x               [2], [2]             "
            << shape(plan(13).report.originalIR, "add ") << ", "
            << shape(plan(28).report.originalIR, "multiply %2") << '\n'
            << "2 + x, x + 2               [2], [2]             "
            << shape(ir, "add %1 %0") << ", " << shape(ir, "add %0 %1") << '\n'
            << "2 * x, x * 2               [2], [2]             "
            << shape(ir, "multiply %1 %0") << ", " << shape(ir, "multiply %0 %1") << '\n'
            << R"(
[3] PASS  Constants keep their shapes. Bad data size rejected.
[4] PASS  A scalar on either side preserves the vector shape.
)";
        break;
    }
    case 4:
        out << need({5, 6, 7},
                    "[5-7]\nWhich code must the compiler error out?\n");
        out << R"([5] Add [2,3] + [3] or multiply [3] * [2,3]
    Expected   elementwise operands must match or be scalar
)"
            << "    Add        " << checks[5].received.at(0) << "\n    Multiply   " << checks[5].received.at(1)
            << "\n\n[6] Matrix product     [2,3] x [3,4]     Expected [2,4]   Got " << checks[6].received.at(0) << '\n'
            << R"(    Try [2,3] x [2,3]
    Expected   matmul inner dimensions differ
)"
            << "    Received   " << checks[6].received.at(1) << '\n'
            << R"(    Try a vector [3] x a matrix [2,3]
    Expected   matmul needs two matrices
)"
            << "    Received   " << checks[6].received.at(2) << '\n'
            << R"(
[7] Test graphs with broken connections
    Node 1 refers to a node that does not exist.
    Expected   missing dependency at node 1
)"
            << "    Received   " << checks[7].received.at(0) << '\n'
            << R"(    Nodes 1 and 2 need each other.
    Expected   cycle or forward dependency at node 1
)"
            << "    Received   " << checks[7].received.at(1) << '\n'
            << "[5] PASS  Shapes    [6] PASS  Matrix rules    [7] PASS  Dependencies\n";
        break;
    case 5:
        out << need({8},
                    "[8]\nHow does the program know which input is which?\n");
        out << R"(
We declared x first, lets give it y first.

    y = [4, 5, 6]       x = [1, 2, 3]

Name         Expected       Reference      Compiled
)"
            << "sum [3]      " << table(run(8), "sum", 15, -1, nullptr, true)
            << R"(
Leave out y
    Expected   missing input 'y'
)"
            << "    Received   " << checks[8].received.at(0) << '\n'
            << R"(
Supply x = [1, 2]
    Expected   input 'x': expected length 3, got 2
)"
            << "    Received   " << checks[8].received.at(1) << '\n'
            << "\n[8] PASS  Inputs are checked by name and length.\n";
        break;
    case 6:
        out << need({9, 10, 11},
                    "[9-11]\nDoes the same operation work on different shapes?\n");
        out << R"(
                                   Expected    Reference   Compiled
)";
        for (int n : {9, 10}) {
            string op = n == 9 ? " + " : " * ";
            out << (n == 9 ? "[9]  Addition\n" : "[10] Element-by-element multiplication\n")
                << pad("     -3" + op + "-3", 35) << table(run(n), "s", 12)
                << pad("     [2,-1]" + op + "[2,-1]", 35) << table(run(n), "v", 12)
                << pad("     [3,4]" + op + "[3,4]  (1 x 2)", 35) << table(run(n), "m", 12) << '\n';
        }
        out << R"([11] Broadcasting means using one number at every position.
     x = [-1,3]
)"
            << pad("     2 + x", 35) << table(run(11), "a", 12)
            << pad("     x + 2", 35) << table(run(11), "b", 12)
            << pad("     2 * x", 35) << table(run(11), "c", 12)
            << pad("     x * 2", 35) << table(run(11), "d", 12)
            << "\n[9] PASS  Addition   [10] PASS  Multiplication   [11] PASS  Both sides\n";
        break;
    case 7:
        out << need({13, 14},
                    "[13, 14]\nWhat if the client wants the intermediate answer too?\n");
        out << R"(
Tensor IR                                   Graph
)"
            << side(excerpt(plan(13).report.originalIR, "%0", 6), 44,
                    {" x ------> output x", "/ \\", " add ----> output twice", "/   \\",
                     "multiply -> output square"})
            << R"(
x = [2,-3]        twice = x + x        square = twice * twice

Output           Expected        Reference       Compiled
)";
        for (string name : {"x", "twice", "square"})
            out << pad(name, 17) << table(run(14), name, 16);
        out << R"(
[13] PASS  Both operands use the same intermediate result.
[14] PASS  All three requested names and values came back.
)";
        break;
    }
    return out.str();
}

std::string Presentation::loops(int page) {
    std::ostringstream out;
    switch (page) {
    case 8: {
        out << need({15, 17, 19, 24, 27},
                    "[15, 17, 19, 24, 27]\nWhat did the compiler generate for x + y?\n");
        const auto& c = plan(24).counters;
        out << R"(
Loop IR                                     Graph
)"
            << side(excerpt(plan(15).report.loweredIR, "buffer", 9), 44,
                    {"x [1,2,3]   y [4,5,6]", "    |           |", "   b0          b1",
                     "    \\           /", "     read both", "         |", "        add", "         |",
                     "   b2 [5,7,9]"})
            << R"(
[15] Buffers hold the values. The loop visits positions 0, 1 and 2.
[17] Worked example at position 1: b0[1] + b1[1] = 2 + 5 = 7.
)"
            << "[19] Three positions, one write per position. Observed writes = "
            << plan(19).counters.stores << ".\n"
            << R"(
[24]                 Reads      Adds      Multiplies      Writes
     Expected            6         3               0           3
)"
            << "     Executed" << std::setw(13) << c.loads << std::setw(10) << c.additions
            << std::setw(16) << c.multiplications << std::setw(12) << c.stores << "\n\n"
            << "[27] " << answer(run(27), "sum") << "   All five checks PASS\n";
        break;
    }
    case 9: {
        out << need({16, 18, 22, 26},
                    "[16, 18, 22, 26]\nWhen does a value need an instruction?\n");
        const auto& m = run(26).compiled.at("m");
        out << R"(
Generated buffer declarations                   Graph
)"
            << side(excerpt(plan(16).report.loweredIR, "buffer", 3), 48,
                    {" 3        -> s", " [4,5]    -> v", " [[6,7]]  -> m"})
            << "\n[16] Initializers supply the data. Expected 0 stores. Executed "
            << plan(16).counters.stores << ".\n[26] Matrix expected [1,2] with [6,7]. Got "
            << m.spec().describe() << " with " << values(m) << ".\n"
            << "\n[22] Scalar input x = 3\n     (x + 2) * 2       Expected 10    Reference "
            << values(run(22).reference.at("y")) << "    Compiled " << values(run(22).compiled.at("y"))
            << '\n' << R"(
[18] Try to visit 0, 1, 2, 3 in a buffer with only 3 elements.
     First invalid position = 3
     Expected      out of bounds access to b0
)"
            << "     Read rejected " << checks[18].received.at(0) << "\n     Write rejected " << checks[18].received.at(1)
            << "\n\nAll four checks PASS. The verifier caught both invalid loops.\n";
        break;
    }
    case 10:
        out << need({28, 29},
                    "[28, 29]\nHow does one number multiply a whole vector?\n");
        out << R"(
[28] x = [2,-1]     x * x                     Graph
)"
            << side(excerpt(plan(28).report.loweredIR, "for i4 ", 6), 46,
                    {"x       x", " \\     /", "multiply", "    |", "  [4,1]"}, 5)
            << "     " << answer(run(28), "v") << '\n'
            << R"(
[29] x = [-1,3]     2 + x                     Graph
)"
            << side(excerpt(plan(29).report.loweredIR, "for i0 ", 6), 46,
                    {"2       x", " \\     /", "   add", "    |", "  [1,5]"}, 5)
            << "     " << answer(run(29), "a") << '\n'
            << R"(
[28] PASS  Two indexed reads.   [29] PASS  The scalar index stays at 0.
)";
        break;
    case 11:
        out << need({12, 30},
                    "[12, 30]\nHow do we lower matrix multiplication?\n");
        out << R"(    A [2,3]            W [3,2]               Y [2,2]

    [1  2  3]          [ 7   8]              [ 58   64]
    [4  5  6]     x    [ 9  10]       =      [139  154]
                       [11  12]

First row of A, first column of W

    1 * 7  +  2 * 9  +  3 * 11  =  7 + 18 + 33  =  58

Tensor IR                                   Graph
)"
            << side(excerpt(plan(12).report.originalIR, "%0", 4), 44,
                    {"A       W", " \\     /", " matmul", "    |", "    Y"})
            << "Expected              Reference             Compiled\n"
            << product(run(12), 0, 3, 22) << product(run(12), 1, 3, 22)
            << "\n[12] PASS  All four entries match the hand calculation.\n";
        break;
    case 12: {
        out << need({20, 21, 23, 30},
                    "[20, 21, 23, 30]\nWhere does the running total reset?\n");
        const auto& c = plan(30).counters;
        out << R"(Generated loop IR                              One output cell
)"
            << side(excerpt(plan(30).report.loweredIR, "for ", 12), 46,
                    {" choose row of A", " choose column of W", " reset total", " take three pairs",
                     "   A       W", "    \\     /", "   multiply", "      |", " add to total", "      |",
                     "write one cell"})
            << R"(
[20] i0 = row, i1 = column, i2 = position within the pair of vectors.
[21] A[1,2] is at offset 1 * 3 + 2 = 5. Its value is 6.
[23] First cell: 0 -> 7 -> 25 -> 58. Next cell starts at 0.
[30] Four cells       Reads      Multiplies      Adds      Writes
     Expected            24              12        12           4
)"
            << "     Executed" << std::setw(14) << c.loads << std::setw(16) << c.multiplications
            << std::setw(10) << c.additions << std::setw(12) << c.stores
            << "\nAll four checks PASS. The generated loops produced all four answers.\n";
        break;
    }
    case 13: {
        out << need({25, 31},
                    "[25, 31]\nHow many times did we calculate twice?\n");
        const auto& ir = plan(31).report.loweredIR;
        const auto& output = run(31).compiled;
        auto buffers = excerpt(plan(25).report.loweredIR, "buffer", 3);
        buffers.push_back("");
        buffers.push_back("Generated instructions, selected lines");
        out << R"(
Buffer IR                                      Graph
)"
            << side(buffers, 47,
                    {" x --------> x", " | \\", " add ------> twice", " | \\", " multiply -> square"})
            << line(ir, "store t3") << '\n';
        for (const auto& step : excerpt(ir, "t5 = load", 4)) out << step << '\n';
        out << R"(
[25] x is both an input and an output. Both names use b0.
[31] Write two elements of twice, then two elements of square.

)"
            << "     Expected stores   4         Executed stores   " << plan(31).counters.stores
            << "\n\nOutput      x = " << values(output.at("x")) << "     twice = "
            << values(output.at("twice")) << "     square = " << values(output.at("square"))
            << "\n[25] PASS  Correct buffers.   [31] PASS  One addition loop.\n";
        break;
    }
    }
    return out.str();
}

std::string Presentation::optimizations(int page) {
    std::ostringstream out;
    switch (page) {
    case 14: {
        out << need({32, 33, 34},
                    "[32-34]\nWhich branches can disappear?\n");
        const auto& report = plan(33).report;
        auto lines = excerpt(report.originalIR, "%1 =", 5);
        lines.push_back("");
        lines.push_back("After dead code elimination");
        for (auto& entry : excerpt(report.passes.at(0).graphIR, "%1 =", 5)) lines.push_back(entry);
        out << R"(x = [2,3]         s = x + x         Return a and b.

Original IR, selected lines                 Graph
)"
            << side(lines, 36,
                    {"         x + x", "           |", "           s", "  +--------+--------+",
                     " s*x      s*s      s+x", "  |        |        |", "  a       + x       b",
                     "           |", "        unused"})
            << R"(
                                     Expected removed     Removed
)"
            << "[32] Only s*s is unused                       1              "
            << plan(32).report.passes.at(0).changed
            << "\n[33] Both s*s and the following +x are unused  2              "
            << report.passes.at(0).changed
            << "\n[34] Keep both answers    Expected a=[8,18] b=[6,9]   Got a="
            << values(run(34).compiled.at("a")) << " b=" << values(run(34).compiled.at("b"))
            << "\n[32-34] PASS  Both outputs still depend on s. It stays.\n";
        break;
    }
    case 15:
        out << need({35, 36},
                    "[35, 36]\nIf we delete the duplicate, what else has to change?\n");
        out << R"(
x = [1,2]     y = [3,4]     %0 is x, %1 is y

Before sharing                               Graph
)"
            << side(excerpt(plan(36).report.originalIR, "%2 =", 8), 45,
                    {"x + y     x + y", "  |         |", "  a       alias", "  |         | \\",
                     "  +----*----+  + y", "       |        |", "       p        q"})
            << R"(
The duplicate %3 has three jobs.

    1. Supply the second operand of p.
    2. Supply the first operand of q.
    3. Supply the output named alias.

Can we remove %3 and keep all three connections?
)";
        break;
    case 16:
        out << need({35, 36, 37},
                    "[35-37]\nOne addition now serves all three connections.\n");
        out << R"(
After common subexpression elimination        Graph
)"
            << side(excerpt(plan(36).report.passes.at(0).graphIR, "%2 =", 7), 39,
                    {"       x + y", "         |", "       %2 ----> a, alias", "      /   \\",
                     " %2 * %2   %2 + y", "     |        |", "     p        q"})
            << "\n[35] Expected 1 merge. Observed " << plan(35).report.passes.at(0).changed
            << " merge.\n[36] Output    Expected      Reference     Unoptimized   Optimized\n";
        for (string name : {"a", "alias", "p", "q"})
            out << "     " << pad(name, 10)
                << table(run(36), name, 14, -1, &plan(36, 1).runs.at(0).compiled);
        out << "\n[37] Different graph: x + 2, y + 2, x + 3\n     Expected 0 merges. Observed "
            << plan(37).report.passes.at(0).changed << " merges.\n"
            << "\n[35-37] PASS  Both consumers and both names survived the merge.\n";
        break;
    case 17: {
        out << need({38, 39, 40},
                    "[38-40]\nWhich answers can we calculate before x arrives?\n");
        const auto& report = plan(40).report;
        const auto& before = report.originalIR;
        const auto& after = report.passes.at(0).graphIR;
        Lines lines{line(before, "%2 ="), line(before, "%3 ="), line(before, "%5 ="), "",
                    "After folding", line(after, "%2 ="), line(after, "%3 ="), line(after, "%5 =")};
        out << R"(
Expression           Expected constant   Compiled constant    Stores
)"
            << "[38] 2 + 3                  5                    "
            << pad(values(run(38).compiled.at("s")), 17) << plan(38).counters.stores
            << "\n[39] 2 * [1,3]             [2,6]                "
            << pad(values(run(39).compiled.at("v")), 18) << plan(39).counters.stores << '\n'
            << R"(
[40] y = x + (2 * [1,3] + 2)

Before folding                            Graph
)"
            << side(lines, 42,
                    {"2 * [1,3]", "    |", "   + 2", "    |", "[4,8]    x", "    \\    /", "     add",
                     "      |", "      y"})
            << (report.passes.at(0).changed == 2 ? "Two" : to_string(report.passes.at(0).changed))
            << " expressions folded. One addition still needs x.\n"
            << "x = [1,2]     Expected [5,10]     Reference " << values(run(40).reference.at("y"))
            << "     Compiled " << values(run(40).compiled.at("y"))
            << "\n\n[38-40] PASS  Only " << (plan(40).counters.stores == 2 ? "two" : to_string(plan(40).counters.stores))
            << " result elements are written at run time.\n";
        break;
    }
    case 18:
        out << need({41},
                    "[41]\nCan one optimization reveal work for another?\n");
        out << '\n' << "Original IR excerpts, " << plan(41).report.passes.at(0).nodesBefore
            << " nodes               Graph\n"
            << side(excerpt(plan(41).report.originalIR, "%3 =", 6), 44,
                    {" 2 + 3       5", "   |         |", " x + %4    x + %3", "   |         |",
                     " first     second", "    \\       /", "    multiply", "       |", "     square",
                     "x * x -> unused"})
            << R"(
Same answer, but the inputs aren't the same here.
One receives the result of 2 + 3. The other receives a literal 5.

)";
        break;
    case 19: {
        out << need({41},
                    "[41]\nHow did nine nodes become four?\n");
        const auto& steps = plan(41).report.passes;
        auto change = [&](int i) {
            const auto& step = steps.at(i);
            return to_string(step.nodesBefore) + " -> " + to_string(step.nodesAfter) + " nodes";
        };
        out << "1. Fold constants        " << change(0) << "         Graph\n"
            << side(excerpt(steps.at(0).graphIR, "%3 =", 4), 43,
                    {"  5       5", "  |       |", "x + 5   x + 5"})
            << "One calculation became a literal. It still occupies a node.\n\n"
            << "2. Share duplicates      " << change(1) << "         x + 5\n"
            << side(excerpt(steps.at(1).graphIR, "%4 =", 2), 46,
                    {" |----> first, second", "/ \\"})
            << "The two 5s merge, then both additions merge.   multiply -> square\n\n"
            << "3. Remove unused work    " << change(2) << "         x     5\n"
            << side(excerpt(steps.at(2).graphIR, "%2 =", 2), 46,
                    {" \\   /", "  add ----> first, second"})
            << R"(The old 2, 3 and unused x*x disappear.          /   \
                                              multiply -> square
x = [1,2,3]        Expected       Reference      Unoptimized    Optimized
)"
            << "first, second      " << table(run(41), "first", 15, -1, &plan(41, 1).runs.at(0).compiled)
            << "square             " << table(run(41), "square", 15, -1, &plan(41, 1).runs.at(0).compiled)
            << "[41] PASS  All three named answers are unchanged.\n";
        break;
    }
    case 20: {
        out << need({46},
                    "[46]\nWhat happens if we switch off just one pass?\n");
        auto nodes = [](const CompilationReport& report) {
            if (!report.passes.empty()) return report.passes.back().nodesAfter;
            std::size_t count = 0;
            std::istringstream ir{report.originalIR};
            for (string row; std::getline(ir, row); ) if (row.starts_with("%")) ++count;
            return count;
        };
        auto action = [](const CompilationReport& report, const string& name, const string& expected) {
            for (const auto& pass : report.passes) {
                if (pass.action == name)
                    return expected.empty() ? to_string(pass.changed) + " " + name
                                            : expected + " / " + to_string(pass.changed);
            }
            return string("off");
        };
        out << R"(
Client setting       Folded       Merged       Removed      Final nodes
)";
        Lines labels{"Default", "--no-fold", "--no-cse", "--no-dce"};
        for (int i = 0; i < 4; ++i) {
            const auto& report = plan(46, i).report;
            out << pad(labels[i], 22) << pad(action(report, "folded", "1"), 13)
                << pad(action(report, "merged", i == 1 ? "0" : "2"), 13)
                << pad(action(report, "removed", i == 1 ? "1" : "3"), 18) << nodes(report) << '\n';
        }
        const auto& selected = pipeline.programs.empty() ? plan(46) : pipeline.programs.at(0);
        const auto& report = selected.report;
        const auto& answers = selected.runs.at(0).compiled;
        out << R"(
off = the pass never ran.  0 = the pass ran and found nothing.

)"
            << "Selected     Folding " << (passes.constantFolding ? "ON " : "OFF")
            << "    Sharing " << (passes.cse ? "ON " : "OFF")
            << "    Removal " << (passes.deadCodeElimination ? "ON" : "OFF") << '\n'
            << "Report       " << pad(action(report, "folded", ""), 15)
            << pad(action(report, "merged", ""), 15) << pad(action(report, "removed", ""), 15)
            << nodes(report) << " nodes\nAnswers      first " << values(answers.at("first"))
            << "    second " << values(answers.at("second")) << "    square " << values(answers.at("square"))
            << '\n' << R"(
[46] PASS  All four settings preserve the three answers.

[F] Toggle folding    [C] Toggle sharing    [D] Toggle removal
)";
        break;
    }
    }
    return out.str();
}

std::string Presentation::clients(int page) {
    std::ostringstream out;
    switch (page) {
    case 21:
        out << need({42, 43, 44, 45},
                    "[42-45]\nWhat can a client build with those operations?\n");
        out << R"(
                            Expected        Reference       Compiled
[42] y = 2*x + 1
)"
            << "     x = [-2,0,3]     y     " << table(run(42), "y", 16)
            << R"(
[43] Y = XW + B       Same rectangular product, plus [ 1 -1]
                                                     [ 2 -2]
)"
            << "                      Y     " << product(run(43), 0, 3, 16)
            << "                            " << product(run(43), 1, 3, 16)
            << "\n[44] Shared branch    x = [1,2,3]\n";
        for (string name : {"first", "second", "square"})
            out << std::setw(23) << name << "     " << table(run(44), name, 16);
        out << "\n[45] Two-layer network      H = XW1 + B1     Y = HW2 + B2\n"
            << "     X = [2,3]        H     " << table(run(45), "H", 16)
            << "                      Y     " << table(run(45), "Y", 16)
            << "\n[42-45] PASS  All four clients agree with their expected answers.\n";
        break;
    case 22:
        out << need({47},
                    "[47]\nDoes changing the input require another compilation?\n");
        if (checks[47].compilations != 1 || checks[47].executions != 2)
            throw std::runtime_error("Expected one compile and two runs, got " +
                to_string(checks[47].compilations) + " and " + to_string(checks[47].executions));
        out << R"(
    const auto program = Compiler{}.compile(graph);
    auto first  = program.run(inputs1);
    auto second = program.run(inputs2);

                     One compiled network
                         /          \
                      Run 1        Run 2

Input          Output     Expected       Reference      Compiled
)"
            << "X = [2,3]        H        " << table(run(47), "H", 15)
            << "                 Y        " << table(run(47), "Y", 15)
            << "\nX = [-1,2]       H        " << table(run(47, 1), "H", 15)
            << "                 Y        " << table(run(47, 1), "Y", 15)
            << "\nObserved calls for this client      compile = " << checks[47].compilations
            << "       run = " << checks[47].executions
            << "\n\n[47] PASS  Same program, fresh results for both inputs.\n";
        break;
    case 23:
        out << need({48},
                    "[48]\nWhich two images best match each query?\n");
        out << R"(
Each image is represented by two numbers. Multiply the query matrix
by the candidate matrix to get one score per query and image.

Queries          Candidates by ID             Similarity scores
[1  0]           [ 3   5   1   3   3]         [ 3   5   1   3   3]
[0  1]     x     [-1  -5   2   2  -1]    =    [-1  -5   2   2  -1]

Image ID           0   1  |  2   3  |  4
Query A            3   5  |  1   3  |  3
Query B           -1  -5  |  2   2  | -1
                   block 1   block 2   block 3

                  Expected        Reference       Compiled
)"
            << "A scores          " << table(run(48), "scores", 16, 0)
            << "A image IDs       " << table(run(48), "indices", 16, 0)
            << "B scores          " << table(run(48), "scores", 16, 1)
            << "B image IDs       " << table(run(48), "indices", 16, 1)
            << R"(
[48] PASS  Images 0, 3 and 4 tie for A's last place across three blocks.
The smaller ID wins. Image 0 keeps second place.
)";
        break;
    case 24: {
        out << need({48},
                    "[48]\nWhat has changed now that an operation can return two answers?\n");
        const auto& ir = plan(48).report.originalIR;
        auto lines = wrappedTopK(ir);
        lines.insert(lines.begin(), line(ir, "matmul"));
        lines.push_back(line(ir, "output \"indices\""));
        lines.push_back(line(ir, "output \"scores\""));
        lines.push_back("");
        lines.push_back("%3   = first result, the scores");
        lines.push_back("%3.1 = second result, the column IDs");
        out << R"(
    auto [scores, indices] = b.topK(matrix, 2);

Tensor IR, wrapped                               Graph
)"
            << side(lines, 45,
                    {"queries  candidates", "    \\      /", "    matmul", "       |", "     TopK",
                     "    /    \\", "scores    IDs", "  [2,2]   [2,2]"})
            << R"(
Three client requests, same query A          Expected      Compiled
)";
        auto request = [&](int index, const string& label) {
            const auto& sample = plan(48, index).runs.at(0);
            auto pair = [](const Results& results) {
                string text;
                if (results.contains("scores")) text = values(results.at("scores"), 0);
                if (results.contains("indices"))
                    text += (text.empty() ? "" : " ") + values(results.at("indices"), 0);
                return text;
            };
            out << pad(label, 45) << pad(pair(sample.expected), 14) << pair(sample.compiled) << '\n';
        };
        request(1, "Return only scores");
        request(2, "Return only IDs");
        request(0, "Return both");
        out << R"(
Both results have the same shape. Checking shapes alone would
miss a compiler that accidentally returned scores instead of IDs.
)";
        break;
    }
    case 25: {
        out << need({48},
                    "[48]\nCan the optimizer merge two TopKs and keep both result numbers?\n");
        const auto& example = plan(48, 3);
        const auto& ir = example.report.passes.at(2).graphIR;
        const auto& sample = example.runs.at(0);
        auto lines = wrappedTopK(ir);
        lines.push_back(line(ir, "add %1.1 %1"));
        lines.push_back(line(ir, "output \"a\""));
        lines.push_back(line(ir, "output \"alias\""));
        lines.push_back("");
        lines.push_back("First row         Expected    Optimized");
        auto result = [&](const string& label, const string& name) {
            lines.push_back(pad(label, 18) + pad(values(sample.expected.at(name), 0), 12)
                            + values(sample.compiled.at(name), 0));
        };
        result("IDs and alias", "a");
        result("Scores", "s");
        result("IDs + scores", "sum");
        out << R"(
One row of scores: [-3,-1,-1,-4]

Before sharing                             Graph
  first  = TopK(x, 2)                       x ----> TopK ----> IDs
  second = TopK(x, 2)                       |
  sum = first.IDs + second.scores           +----> TopK ----> scores

Optimized IR, selected lines               Graph
)"
            << side(lines, 47,
                    {"      x", "      |", "     TopK", "     /   \\", "  IDs     scores", "    \\     /",
                     "      add", "       |", "    [0,1]"})
            << "\nOne duplicate merged. The IDs and scores still feed different inputs.\n";
        break;
    }
    }
    return out.str();
}

std::string Presentation::fusion(int page) {
    std::ostringstream out;
    switch (page) {
    case 26:
        return R"([49]
Do we have to keep every similarity score?
Worked example: 100 queries, 1,000,000 images, best 10 per query

    100 x 1,000,000 scores x 4 bytes = 400 MB of intermediate scores
    100 x 10 winners                 = 1,000 score and ID pairs

Ordinary execution                     Fused execution

  queries    candidates                  queries    candidates
     \         /                            \         /
       matmul                           score one block <-------+
          |                                    |                |
    all 100,000,000 scores              update best 10 pairs    |
          |                                    |                |
         TopK                             more images? ---------+
          |                                    |
       winners                              winners

Fusion combines scoring and selection. Each block can reuse the
same space once its candidates have competed for a place.

Next: the five images we can check by hand.
)";
    case 27:
        out << need({49},
                    "[49]\nWhat happens when the next block is here\n");
        out << R"(
Worked example for query A, keep two pairs.

                   Block 1     Block 2     Block 3
Image IDs            0  1        2  3        4
Scores               3  5        1  3        3

Step     Reused score buffer      Best pair     Second pair
  1            [3,5]                (5,1)          (3,0)
  2            [1,3]                (5,1)          (3,0)
  3            [3,-]                (5,1)          (3,0)

Image 3 ties image 0. Image 4 ties it again. Image 0 wins both ties.
The last block has one image. Its second slot must never be read.

Result       Expected       Reference       Fused
)"
            << "Scores       " << table(run(49), "scores", 16, 0)
            << "IDs          " << table(run(49), "indices", 16, 0);
        break;
    case 28: {
        out << need({49, 48},
                    "[49]\nWhere did the full score matrix go?\n");
        const auto& report = plan(49).report;
        const auto& ir = report.loweredIR;
        auto scratch = scoreBuffer(plan(49));
        auto buffer = scratch.substr(0, scratch.find(' '));
        auto printBuffer = [&](const string& label, const Observation& observation) {
            auto bytes = observation.memory.temporaryBytes;
            out << pad(label, 25) << pad(scoreBuffer(observation), 12) << std::setw(2)
                << bytes / sizeof(float) << " scores     " << std::setw(2) << bytes << " bytes\n";
        };
        out << '\n' << "Fusion requested: yes      Report: " << line(report.format(), "Matmul + TopK") << "\n\n";
        printBuffer("Ordinary score buffer", plan(48));
        printBuffer("Fused score buffer", plan(49));
        auto step = [&](const string& marker) {
            auto text = line(ir, marker);
            return text.substr(text.find_first_not_of(' '));
        };
        Lines lines{step("for i1 "), "  " + step("for i5 "), "    " + step(" = t8 * "),
                    "    " + step(" = t11 + "), "    " + step("-> " + buffer + "["),
                    "  " + step("    }"), "  " + step("for i12 "),
                    "    " + step("load " + buffer + "["), "    " + step(" = float(")};
        out << "\nGenerated loop IR, selected lines                     Graph\n"
            << side(lines, 52, {"  3 blocks", "      |", " score block", "      |", "   " + scratch,
                               "      |", "  read block", "      |", "rank (score, ID)"})
            << '\n' << step("compare_swap") << "\n\nBoth loops stop after image 4. The same "
            << buffer << " serves every block.\nThe only 2 x 5 buffer left is the candidate input.\n";
        break;
    }
    case 29: {
        out << need({49, 48},
                    "[49]\nWhat if we change the queries and reuse both programs?\n");
        const auto& selected = ranking.programs.empty() ? plan(49) : ranking.programs.at(0);
        const auto& ordinary = fused ? plan(48) : selected;
        const auto& blocked = fused ? selected : plan(49);
        auto buffer = scoreBuffer(selected);
        auto marker = fused ? " in block " : "load " + buffer.substr(0, buffer.find(' ')) + "[";
        out << R"(
                 Expected     Reference    Ordinary     Fused
)";
        for (int call : {0, 1}) {
            out << (call ? "\nRun 2   A = [-1,0]   B = [1,1]\n" : "Run 1   A = [1,0]    B = [0,1]\n");
            for (int row : {0, 1}) {
                for (string name : {"scores", "indices"}) {
                    string label = row ? "B " : "A ";
                    label += name == "scores" ? "scores" : "IDs";
                    out << pad(label, 17) << table(blocked.runs.at(call), name, 13, row,
                                                   &ordinary.runs.at(call).compiled);
                }
            }
        }
        out << R"(
[49] PASS  Both programs returned the same scores and IDs on both runs.

)"
            << "Selected: " << (selected.report.fusedTopK ? "fused" : "ordinary")
            << "     Block width: " << (fused ? to_string(width) : "-")
            << "     Score buffer: " << selected.memory.temporaryBytes << " bytes\n"
            << line(selected.report.format(), "Matmul + TopK") << '\n'
            << line(selected.report.loweredIR, marker) << '\n'
            << "[F] Switch ordinary/fused" << (fused ? "    [W] Cycle block width 2, 3, 5" : "") << '\n';
        break;
    }
    case 30: {
        out << need({50},
                    "[50]\nWhat grows when we add more candidate images?\n");
        out << R"(
2 queries     2 features     2 winners per query     Block width 2

Candidates   Input bytes   Ordinary scratch   Fused scratch   Saving
)";
        auto last = plan(50, 5).memory;
        std::size_t previous = 0;
        for (int i : {0, 2, 4}) {
            auto a = plan(50, i).memory, b = plan(50, i + 1).memory;
            auto count = a.temporaryBytes / (2 * sizeof(float));
            if (a.inputBytes != b.inputBytes || a.outputBytes != last.outputBytes ||
                b.outputBytes != last.outputBytes || a.resultBytes != last.resultBytes ||
                b.resultBytes != last.resultBytes || b.scratchBytes() != last.scratchBytes() ||
                a.scratchBytes() <= previous)
                throw std::runtime_error("Unexpected memory plan at " + to_string(count) +
                                         " candidates\n" + a.format() + "\n" + b.format());
            previous = a.scratchBytes();
            double saving = 100.0 * (1.0 - double(b.scratchBytes()) / a.scratchBytes());
            out << std::setw(10) << commas(count) << std::setw(14) << commas(a.inputBytes)
                << std::setw(19) << bytes(a.scratchBytes()) << std::setw(16) << bytes(b.scratchBytes())
                << std::fixed << std::setprecision(1) << std::setw(8) << saving << "%\n";
        }
        out << R"(
Where did the working memory go at 4,096 candidates?

                           Score buffer    Local slots      Scratch
)";
        for (int i : {4, 5}) {
            const auto& memory = plan(50, i).memory;
            out << pad(i == 4 ? "Ordinary" : "Fused", 25) << std::setw(14) << bytes(memory.temporaryBytes)
                << std::setw(15) << bytes(memory.localBytes) << std::setw(13) << bytes(memory.scratchBytes())
                << '\n';
        }
        out << "\nBoth plans also have " << bytes(last.outputBytes) << " of output buffers and "
            << bytes(last.resultBytes) << " of result copies.\n"
            << "Scratch counts temporary buffers and local slots only.\n"
            << "Fused scratch stays at " << bytes(last.scratchBytes()) << " for all three sizes.\n"
            << "\n[50] PASS  All three sizes agree with the reference on scores and IDs.\n";
        break;
    }
    case 31: {
        out << need({51, 49},
                    "[51]\nWhat if the client also wants every similarity score?\n");
        const auto& selected = fallback.programs.empty() ? plan(51) : fallback.programs.at(0);
        const auto& sample = selected.runs.at(0);
        const auto& ranked = matrix ? plan(49) : selected;
        const auto& full = matrix ? selected : plan(51);
        auto outputs = excerpt(selected.report.originalIR, "output ", matrix ? 3 : 2);
        out << '\n' << (matrix ? "    outputs.emplace(\"matrix\", matrix);\n" : "    // outputs.emplace(\"matrix\", matrix);\n")
            << "\nTensor IR, selected outputs                    Graph\n"
            << side(outputs, 45, {matrix ? "  matmul ---> matrix" : "  matmul", "     |",
                                  "   TopK", "   /  \\", "scores IDs"})
            << "Client asks for                  Fusion requested    Applied\n"
            << "Scores and IDs only                     yes            " << (ranked.report.fusedTopK ? "yes" : "no")
            << "\nScores, IDs and full matrix             yes            " << (full.report.fusedTopK ? "yes" : "no")
            << "\n\nRun 1               Expected          Reference         Compiled\n";
        if (matrix)
            out << "Matrix row A        " << table(sample, "matrix", 18, 0)
                << "Matrix row B        " << table(sample, "matrix", 18, 1);
        for (string name : {"scores", "indices"}) {
            auto rows = [&](const Results& r) {
                return values(r.at(name), 0) + " " + values(r.at(name), 1);
            };
            out << pad(name == "scores" ? "Scores A / B" : "IDs A / B", 20)
                << pad(rows(sample.expected), 18) << pad(rows(sample.reference), 18)
                << rows(sample.compiled) << '\n';
        }
        out << (matrix ? "\n[51] PASS  The matrix and both ranked results survive on both runs.\n"
                       : "\n[51] PASS  Both ranked results survive on both runs. Fusion applied.\n")
            << "[M] Toggle the matrix output\n";
        break;
    }
    }
    return out.str();
}

std::string Presentation::llvm() {
    std::ostringstream out;
    out << need({42}, "LLVM export\nCan we run the generated loops as native code?\n");
    current = 0;
    string ir;
    try {
        ir = artifact(42, checks[42]);
    } catch (const std::exception& error) {
        failed = true;
        return "LLVM export\nCan we run the generated loops as native code?\n\n" +
               failure(error.what(), 16) + "Run make check-llvm before presenting.\n";
    }
    auto lines = excerpt(plan(42).report.loweredIR, "for ", 6);
    lines.push_back("");
    lines.push_back("Generated LLVM IR, selected lines");
    lines.push_back(line(ir, "define void @minixla_run"));
    out << R"(
So far the MiniXLA interpreter has executed each loop instruction.
A second consumer of the same program can now write LLVM IR.

MiniXLA loop IR, vector client                 Execution paths
)"
        << side(lines, 41,
                {"       Loop program", "        /        \\", " Interpreter   LLVM emitter",
                 "      |            |", "    Result      LLVM IR", "                   |",
                 "                 Clang", "                   |", "              Native code"})
        << line(ir, "phi i64") << '\n' << line(ir, "icmp ult") << '\n'
        << line(ir, "br i1") << '\n' << line(ir, "fmul float") << '\n'
        << R"(
TopK also needs comparisons and conditional choices. The exporter
uses the same decision to select both a winning score and its ID.
)";
    return out.str();
}

std::string Presentation::finish() {
    int core = 0, retrieval = 0, passed = 0;
    for (int n = 1; n <= 51; ++n) {
        if (!seen[n] || !checks[n].failure.empty()) continue;
        if (n <= 47) ++core;
        else ++retrieval;
    }
    if (core != 47 || retrieval != 4) failed = true;

    std::ostringstream out, rows;
    out << "LLVM execution\nDoes the native code preserve the hard cases?\n"
        << "Live native verification from make check-llvm\n";
    try {
        for (int n : {42, 43, 44, 47, 48, 49, 51}) {
            if (!checks[n].failure.empty()) throw std::runtime_error("Check failed: " + to_string(n));
            std::istringstream data{native(n, checks[n])};
            int call = 0;
            for (const auto& sample : plan(n).runs) {
                ++call;
                Results result;
                for (const auto& [name, expected] : sample.expected) {
                    string key, spec;
                    if (!(data >> key >> spec) || name != key || expected.spec().describe() != spec)
                        throw std::runtime_error("Native " + to_string(n) + ": expected " + name + " " +
                            expected.spec().describe() + ", received " + key + " " + spec);
                    auto value = Tensor::zeros(expected.spec());
                    for (std::size_t i = 0; i < value.size(); ++i)
                        if (!(data >> value[i])) throw std::runtime_error("Missing native value for " + name);
                    if (value != expected)
                        throw std::runtime_error("Native " + to_string(n) + " " + name + ": expected " +
                                                 values(expected) + ", received " + values(value));
                    result.emplace(name, value);
                }
                if (n < 48 || (call == 2 && n != 49)) continue;
                auto show = [&](const string& label, const string& name) {
                    rows << pad(label, 21) << pad(values(sample.expected.at(name), 0), 14)
                         << pad(values(sample.reference.at(name), 0), 14)
                         << pad(values(sample.compiled.at(name), 0), 14)
                         << values(result.at(name), 0) << '\n';
                };
                string label = n == 48 ? "Ordinary" : n == 51 ? "Fallback" : "Fused";
                show(label + " " + to_string(call) + " scores", "scores");
                show("           Image IDs", "indices");
                if (n == 51) show("Matrix row A", "matrix");
            }
            string extra;
            if (data >> extra) throw std::runtime_error("Unexpected native output: " + extra);
            ++passed;
        }
        out << "MiniXLA wrote .ll files. Clang compiled them. A C++ driver called\n"
            << "the linked functions repeatedly with different inputs.\n"
            << "Query A, run         Expected      Reference     Lowered       Native\n"
            << rows.str()
            << "\nNative comparison                         Scores   IDs   Full matrix\n"
            << "Ordinary TopK                               PASS   PASS       -\n"
            << "Fused TopK, including the partial block      PASS   PASS       -\n"
            << "Full matrix requested                       PASS   PASS      PASS\n"
            << "Native fixtures   " << passed << "/7 passed, including four earlier client cases.\n";
    } catch (const std::exception& error) {
        failed = true;
        out << failure("FAIL  " + string(error.what()), 14) << "Run make check-llvm before presenting.\n"
            << "Native fixtures   " << passed << "/7 passed.\n";
    }
    out << "Core checks   " << core << "/47       Retrieval checks   " << retrieval << "/4\n";
    return out.str();
}

} // namespace demo
