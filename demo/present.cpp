module;
#include <stdio.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

module demo;
import minixla;
import <exception>;
import <fstream>;
import <iostream>;
import <sstream>;
import <stdexcept>;
import <string>;

namespace demo {
using namespace minixla;

static std::string launch(const std::string& command) {
    // only fixed client paths and fixture numbers are passed to the shell
    auto closePipe = [](FILE* file) { pclose(file); };
    std::unique_ptr<FILE, decltype(closePipe)> pipe{popen((command + " 2>&1").c_str(), "r"), closePipe};
    if (!pipe) throw std::runtime_error("Cannot start " + command);
    std::string output;
    char line[256];
    while (fgets(line, sizeof line, pipe.get())) output += line;
    int status = pclose(pipe.release());
    if (status != 0) {
        auto code = status != -1 && WIFEXITED(status) ? std::to_string(WEXITSTATUS(status)) : "abnormal";
        throw std::runtime_error(command + "\nExpected exit 0, received " + code + "\n" + output);
    }
    return output;
}

std::string artifact(int number, const Evidence& evidence) {
    auto path = "build/" + std::to_string(number) + ".ll";
    std::ifstream file{path};
    if (!file) throw std::runtime_error("LLVM unavailable: missing " + path);
    std::ostringstream ir;
    ir << file.rdbuf();
    if (ir.str() != evidence.llvm)
        throw std::runtime_error("LLVM unavailable: " + path + " differs from this program");
    return ir.str();
}

std::string native(int number, const Evidence& evidence) {
    auto id = std::to_string(number);
    auto binary = "./build/native_" + id;
    artifact(number, evidence);
    struct stat executable{}, source{};
    auto path = "build/" + id + ".ll";
    if (stat(binary.c_str(), &executable) || stat(path.c_str(), &source) ||
        executable.st_mtime < source.st_mtime)
        throw std::runtime_error("LLVM unavailable: missing or stale " + binary);
    return launch(binary + " " + id + " --present");
}

static Evidence observe(const Options& options, bool defaults = false) {
    Evidence data;
    Check check{options, &data};
    evaluate(options.number, check, options);
    if (defaults && options.number == 46) {
        clients(46, check, {false, true, true});
        clients(46, check, {true, false, true});
        clients(46, check, {true, true, false});
    }
    if (!check.ok()) throw std::runtime_error(data.failure.empty() ? "Check failed" : data.failure);
    return data;
}

std::string Presentation::need(std::initializer_list<int> numbers, const std::string& question) {
    std::string errors;
    for (int n : numbers) {
        auto& data = checks[n];
        if (!seen[n]) {
            seen[n] = true;
            try {
                Options options;
                options.number = n;
                data = observe(options, true);
                if (n == 1) data.client = launch("./build/vector_add");
            } catch (const std::exception& error) {
                data.failure = error.what();
            }
        }
        if (!data.failure.empty())
            errors += "[" + std::to_string(n) + "] FAIL\n" + data.failure + "\n";
    }
    if (!errors.empty()) throw std::runtime_error(question + "\n" + errors);
    current = *numbers.begin();
    return question;
}

const Observation& Presentation::plan(int n, int index) const {
    return checks[n].programs.at(index);
}

bool Presentation::toggle(int page, int key) {
    Options options;
    if (page == 20) {
        if (key == 'F') passes.constantFolding = !passes.constantFolding;
        else if (key == 'C') passes.cse = !passes.cse;
        else if (key == 'D') passes.deadCodeElimination = !passes.deadCodeElimination;
        else return false;
        options.passes = passes;
        options.number = 46;
    } else if (page == 29) {
        if (key == 'F') fused = !fused;
        else if (key == 'W' && fused) width = width == 2 ? 3 : width == 3 ? 5 : 2;
        else return false;
        options.passes.blockSize = width;
        options.fusion = fused;
        options.number = 49;
    } else if (page == 31 && key == 'M') {
        matrix = !matrix;
        options.fusion = true;
        options.number = matrix ? 51 : 49;
    } else return false;
    current = page == 31 ? 51 : options.number;
    auto& selected = page == 20 ? pipeline : page == 29 ? ranking : fallback;
    selected = observe(options);
    return true;
}

namespace {
int readKey() {
    termios saved{};
    if (tcgetattr(STDIN_FILENO, &saved) != 0) return std::cin.get();
    auto mode = saved;
    mode.c_lflag &= ~(ICANON | ECHO | ISIG);
    mode.c_cc[VMIN] = 1;
    mode.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSANOW, &mode) != 0) return std::cin.get();
    unsigned char key;
    auto count = read(STDIN_FILENO, &key, 1);
    tcsetattr(STDIN_FILENO, TCSANOW, &saved);
    if (count != 1 || key == 3 || key == 4) return EOF;
    return key;
}

} // namespace

std::string failure(const std::string& message, int limit) {
    std::istringstream input{message};
    std::string result, line;
    for (int i = 0; i < limit && std::getline(input, line); ++i) {
        while (line.size() > 78 && i + 1 < limit) {
            result += line.substr(0, 78) + "\n";
            line.erase(0, 78);
            ++i;
        }
        result += line.substr(0, 78) + "\n";
    }
    return result;
}

int present(bool pause) {
    Presentation talk;
    std::string pages[34];
    int page = 1, key = 0;
    while (true) {
        auto& body = pages[page];
        talk.current = 0;
        try {
            if (body.empty() || talk.toggle(page, key)) body = talk.screen(page);
        } catch (const std::exception& error) {
            talk.failed = true;
            auto n = talk.current;
            if (n) talk.checks[n].failure = error.what();
            body = failure((n ? "[" + std::to_string(n) + "] FAIL\n" : "") + error.what(), 22);
        }
        if (pause || isatty(STDOUT_FILENO)) std::cout << "\033[2J\033[H";
        else if (page > 1) std::cout << '\f';
        std::cout << body;
        if (page == 33) break;
        if (page == 1) std::cout << "[Enter] Begin";
        else if (page == 18) std::cout << "[Enter] Apply constant folding    [B] Back";
        else std::cout << "[Enter] Next    [B] Back";
        if (!pause) {
            std::cout << '\n';
            ++page;
            continue;
        }
        std::cout << std::flush;
        key = readKey();
        if (key == EOF) {
            std::cout << '\n';
            break;
        }
        if (key >= 'a' && key <= 'z') key -= 'a' - 'A';
        if (key == '\n' || key == '\r') ++page;
        else if (key == 'B' && page > 1) --page;
    }
    return talk.failed ? 1 : 0;
}

} // namespace demo
