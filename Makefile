ifneq ($(shell uname -s),Darwin)
CXX := g++-15.2.0
endif

CLANG ?= clang
FLAGS = -std=c++20
compile = $(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS)
library := build/libminixla.a
modules := minixla.tensor minixla minixla-graph minixla-loop minixla.llvm
objects := $(patsubst src/%.cpp,build/%.o,$(wildcard src/*.cpp))
clients := $(patsubst examples/%.cpp,build/%,$(wildcard examples/*.cpp))
tests := build/check build/passes build/core build/inspection build/ranking build/fusion
test_objects := $(patsubst build/%,build/test_%.o,$(tests))
demo_objects := $(patsubst demo/%.cpp,build/demo_%.o,$(wildcard demo/*.cpp))
fixtures := build/invalid.o build/diagnostics.o

.PHONY: all clean check check-llvm
all: $(clients) build/demo

build build/headers:
	mkdir -p $@

# precompile the standard headers used by import <...>
sources := $(wildcard src/*.cc src/*.cpp examples/*.cc examples/*.cpp demo/*.cc demo/*.cpp tests/*.cc tests/*.cpp)
imports = $(shell sed -n 's/^.*import <\(.*\)>;/\1/p' $(1))
headers := $(sort $(call imports,$(sources)))
interfaces := $(modules) examples demo invalid
ifneq ($(findstring clang,$(shell $(CXX) --version)),)
bmi := pcm
CXXFLAGS ?= -O2
FLAGS += -Wall -Wextra -Wpedantic -fcxx-modules -fprebuilt-module-path=build -Wno-experimental-header-units
header_units := $(addsuffix .pcm,$(addprefix build/headers/,$(headers)))
header_flags = $(foreach h,$(call imports,$<),-fmodule-file=build/headers/$(h).pcm)
interface = $(compile) $(header_flags) -x c++-module --precompile $< -o $@
implementation = $(compile) $(header_flags) -c $< -o $@

build/headers/%.pcm: | build/headers
	$(compile) -w -x c++-system-header --precompile $* -o $@

build/%.o: build/%.pcm
	$(compile) -c $< -o $@
else
# GCC writes the module cache in its working directory
bmi := o
FLAGS += -fmodules-ts
# GCC 15 crashes instantiating basic_ostream in these clients
eager_clients := build/demo_main.o build/demo_present.o build/demo_screens.o \
                 build/matrix_bias.o build/network.o build/optimized_graph.o \
                 build/vector_arithmetic.o $(test_objects) build/native.o
FLAGS += $(if $(filter $(eager_clients),$@),-fno-module-lazy)
header_units := $(addprefix build/headers/,$(headers))
interface = cd build && $(compile) -Wall -g -x c++ -c ../$< -o $(@F)
implementation = $(interface)

build/headers/%: | build/headers
	cd build && $(compile) -c -x c++-system-header $*
	touch $@
endif

core := build/minixla.$(bmi)
llvm := build/minixla.llvm.$(bmi)
examples := build/examples.$(bmi)
diagnostics := build/invalid.$(bmi)

$(addsuffix .$(bmi),$(addprefix build/,$(modules))): build/%.$(bmi): src/%.cc
	$(interface)
$(examples): examples/examples.cc $(core)
	$(interface)
build/demo.$(bmi): demo/check.cc $(examples)
	$(interface)
$(diagnostics): tests/invalid.cc
	$(interface)

$(core): build/minixla.tensor.$(bmi)
$(llvm) build/minixla-graph.$(bmi) build/minixla-loop.$(bmi): $(core)

$(objects): build/%.o: src/%.cpp
	$(implementation)
build/tensor.o: build/minixla.tensor.$(bmi)
build/llvm.o: $(llvm)
build/bindings.o: $(core)
graph_and_loop := build/selection.o build/lower.o build/passes.o build/diagnostics.o
build/graph.o build/print.o build/reference.o $(graph_and_loop): build/minixla-graph.$(bmi)
build/execute.o build/validate.o $(graph_and_loop): build/minixla-loop.$(bmi)

$(library): $(objects) $(addsuffix .o,$(addprefix build/,$(modules)))
	$(AR) rcs $@ $^

$(addsuffix .o,$(clients)): build/%.o: examples/%.cpp $(core)
	$(implementation)
$(addsuffix .o,$(filter-out build/vector_add,$(clients))): $(examples)
$(filter-out build/vector_add,$(clients)): build/examples.o

$(demo_objects): build/demo_%.o: demo/%.cpp build/demo.$(bmi)
	$(implementation)
build/demo_check.o: $(llvm)
build/demo_core.o: $(diagnostics)
build/diagnostics.o: tests/invalid.cpp $(diagnostics)
	$(implementation)
build/demo: $(demo_objects) build/demo.o build/examples.o $(fixtures) $(library) | build/vector_add

$(test_objects): build/test_%.o: tests/%.cpp $(core)
	$(implementation)
build/native.o: tests/native.cpp $(examples) $(llvm)
	$(implementation)
build/test_inspection.o: $(diagnostics)
build/inspection: $(fixtures)
build/test_fusion.o: $(llvm)

$(tests): build/%: build/test_%.o $(library)
$(clients): build/%: build/%.o $(library)
build/demo $(tests) $(clients):
	$(CXX) $(LDFLAGS) $(filter %.o,$^) $(library) $(LDLIBS) -o $@

$(addsuffix .$(bmi),$(addprefix build/,$(interfaces))) $(objects) $(demo_objects) \
  $(test_objects) $(addsuffix .o,$(clients)) build/diagnostics.o build/native.o: $(header_units)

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

check-llvm: build/demo build/native.o build/examples.o
	@set -e; for n in 42 43 44 47 48 49 51; do \
		./build/demo --check $$n --llvm build/$$n.ll; \
		$(CLANG) -Wno-override-module -O2 -c build/$$n.ll -o build/ir_$$n.o; \
		$(CXX) $(LDFLAGS) build/native.o build/examples.o build/ir_$$n.o $(library) $(LDLIBS) -o build/native_$$n; \
		./build/native_$$n $$n; \
	done

clean:
	rm -rf build
