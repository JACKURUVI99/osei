build:
	cargo build --release

check:
	cargo test --release

bench: build
	./target/release/osei bench

.PHONY: build check bench
