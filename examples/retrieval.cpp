#include "run.hpp"

int main() {
    return examples::run(examples::retrieval(), {.fuseMatmulTopK = true, .blockSize = 2});
}
