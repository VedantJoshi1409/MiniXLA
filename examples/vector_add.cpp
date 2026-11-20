#include <minixla/minixla.hpp>

int main() {
    const minixla::Bindings inputs{{"x", {1, 2, 3}}, {"y", {4, 5, 6}}};
    return inputs.size() == 2 ? 0 : 1;
}
