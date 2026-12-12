CXXFLAGS ?= -O2
CPPFLAGS += -Iinclude
FLAGS = -std=c++20 -Wall -Wextra -Wpedantic -MMD -MP
objects := $(patsubst src/%.cpp,build/%.o,$(wildcard src/*.cpp))
library := build/libminixla.a
clients := build/vector_add build/optimized_graph

.PHONY: all clean check
all: $(clients)

$(clients): build/%: build/%.o $(library)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(library): $(objects)
	$(AR) rcs $@ $^

build/%.o: src/%.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) -c $< -o $@

build/vector_add.o build/optimized_graph.o: build/%.o: examples/%.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) -c $< -o $@

build:
	mkdir -p $@

build/check build/passes build/core build/inspection: build/%: tests/%.cpp $(library) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) $(LDFLAGS) $< $(library) $(LDLIBS) -o $@

check: all build/check build/core build/passes build/inspection
	./build/vector_add
	./build/optimized_graph
	./build/check
	./build/core
	./build/passes
	./build/inspection

clean:
	rm -rf build

-include $(objects:.o=.d) build/vector_add.d build/optimized_graph.d build/check.d build/core.d build/passes.d build/inspection.d
