import examples;
import <exception>;
import <iostream>;

int main() try {
    return examples::run(examples::network());
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
