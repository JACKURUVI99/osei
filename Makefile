# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 JACKURUVI99 and the OSEI contributors
build:
	cmake -S . -B build -G Ninja
	cmake --build build

check: build
	./build/osei_tests

bench: build
	./build/osei bench

.PHONY: build check bench
