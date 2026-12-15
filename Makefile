CXXFLAGS ?= -O2
CLANG ?= clang
CPPFLAGS += -Iinclude
FLAGS = -std=c++20 -Wall -Wextra -Wpedantic -MMD -MP
objects := $(patsubst src/%.cpp,build/%.o,$(wildcard src/*.cpp))
library := build/libminixla.a
clients := $(patsubst examples/%.cpp,build/%,$(wildcard examples/*.cpp))
tests := build/check build/passes build/core build/inspection build/ranking build/fusion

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
	./build/retrieval
	./build/check
	./build/core
	./build/passes
	./build/inspection
	./build/ranking
	./build/fusion
	./build/demo
	sh tests/demo.sh

.PHONY: check-llvm
check-llvm: build/demo build/native.o
	@set -e; for n in 42 43 44 47 48 49 51; do \
		./build/demo --check $$n --llvm build/$$n.ll; \
		$(CLANG) -Wno-override-module -O2 -c build/$$n.ll -o build/ir_$$n.o; \
		$(CXX) $(LDFLAGS) build/native.o build/ir_$$n.o $(library) $(LDLIBS) -o build/native_$$n; \
		./build/native_$$n $$n; \
	done

build/native.o: tests/native.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) -c $< -o $@

clean:
	rm -rf build

-include $(wildcard build/*.d)
