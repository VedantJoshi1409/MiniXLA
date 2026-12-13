CXXFLAGS ?= -O2
CPPFLAGS += -Iinclude
FLAGS = -std=c++20 -Wall -Wextra -Wpedantic -MMD -MP
objects := $(patsubst src/%.cpp,build/%.o,$(wildcard src/*.cpp))
library := build/libminixla.a
clients := $(patsubst examples/%.cpp,build/%,$(wildcard examples/*.cpp))
tests := build/check build/passes build/core build/inspection

.PHONY: all clean check
all: $(clients) build/demo

demo_objects := $(patsubst demo/%.cpp,build/demo_%.o,$(wildcard demo/*.cpp))

build/demo: $(demo_objects) $(library)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

build/demo_%.o: demo/%.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) -c $< -o $@

$(clients): build/%: build/%.o $(library)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(library): $(objects)
	$(AR) rcs $@ $^

build/%.o: src/%.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) -c $< -o $@

$(addsuffix .o,$(clients)): build/%.o: examples/%.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) -c $< -o $@

build:
	mkdir -p $@

$(tests): build/%: tests/%.cpp $(library) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) $(LDFLAGS) $< $(library) $(LDLIBS) -o $@

check: all $(tests)
	./build/vector_add
	./build/vector_arithmetic
	./build/matrix_bias
	./build/optimized_graph
	./build/network
	./build/check
	./build/core
	./build/passes
	./build/inspection
	./build/demo
	sh tests/demo.sh

clean:
	rm -rf build

-include $(wildcard build/*.d)
