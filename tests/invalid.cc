export module invalid;

// C++ linkage lets the definitions use private minixla types without exporting them
export namespace invalid {
extern "C++" {
void dependency(bool cycle);
void access(bool store);
void local(bool badInitializer);
}
}
