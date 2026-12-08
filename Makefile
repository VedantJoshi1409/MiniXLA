CXXFLAGS ?= -O2
CPPFLAGS += -Iinclude
FLAGS = -std=c++20 -Wall -Wextra -Wpedantic -MMD -MP
objects := $(patsubst src/%.cpp,build/%.o,$(wildcard src/*.cpp))
library := build/libminixla.a
client := build/vector_add

.PHONY: all clean check
all: $(client)

$(client): build/vector_add.o $(library)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(library): $(objects)
	$(AR) rcs $@ $^

build/%.o: src/%.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) -c $< -o $@

build/vector_add.o: examples/vector_add.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) -c $< -o $@

build:
	mkdir -p $@

build/check: tests/check.cpp $(library) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) $(LDFLAGS) $< $(library) $(LDLIBS) -o $@

build/passes: tests/passes.cpp $(library) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) $(LDFLAGS) $< $(library) $(LDLIBS) -o $@

build/core: tests/core.cpp $(library) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(FLAGS) $(LDFLAGS) $< $(library) $(LDLIBS) -o $@

check: all build/check build/core build/passes
	./$(client)
	./build/check
	./build/core
	./build/passes

clean:
	rm -rf build

-include $(objects:.o=.d) build/vector_add.d build/check.d build/core.d build/passes.d
