build:
	cmake -S . -B build -G Ninja
	cmake --build build

check: build
	./build/osei_tests

bench: build
	./build/osei bench

.PHONY: build check bench
