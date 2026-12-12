#include "run.hpp"

int main() try {
    return examples::run(examples::arithmetic());
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
