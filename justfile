set shell := ["bash", "-euo", "pipefail", "-c"]

# Line-coverage floor. Raise it with the change that adds the tests.
coverage_floor := "92"

default:
    @just --list

# Point git at .githooks so pre-push runs `just pre-push`.
hooks:
    git config core.hooksPath .githooks
    @echo "pre-push hook enabled (.githooks/pre-push)"

# Everything a push must pass. CI runs the same recipes, one per job.
pre-push: lint deny test test-pure-rust check-wasm check-fuzz test-wasm test-python coverage

# Formatting, clippy, unused dependencies, and duplicate versions. Rewrites nothing.
lint:
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets --locked -- -D warnings
    cargo machete
    ./scripts/audit-duplicates.sh

# RustSec advisories, licenses, banned crates and sources, from deny.toml.
deny:
    cargo deny check

# nextest does not run doc tests, so `cargo test --doc` follows it.
# CI passes `ci`, a nextest profile that reports every failure.
# Default backend (OpenBLAS) under nextest, then doc tests.
test profile="default":
    cargo nextest run --locked --profile {{ profile }}
    cargo test --doc --locked --features openblas,parallel,serialization

# serialization too: pure-rust plus serialization is what the wasm build uses.
# The pure-rust backend, which needs no system OpenBLAS.
test-pure-rust profile="default":
    cargo nextest run --locked --profile {{ profile }} --no-default-features --features pure-rust,serialization

# The library compiles for wasm32-unknown-unknown.
check-wasm:
    cargo check --locked --target wasm32-unknown-unknown --no-default-features --features wasm

# The gate catches a break before the scheduled fuzz run does.
# The fuzz targets compile on stable (the fuzz crate is its own workspace).
check-fuzz:
    cargo check --locked --manifest-path fuzz/Cargo.toml --bins

# Fuzz both untrusted string seams for `seconds` each; a crash fails the run.
fuzz seconds="60":
    cargo +nightly fuzz run formula_parse -- -max_total_time={{ seconds }}
    cargo +nightly fuzz run json_facade -- -max_total_time={{ seconds }}

# Needs R with arrow, mgcv, gamlss, and jsonlite, plus uv.
# Regenerates the R reference data, then runs the ignored parity test against it.
r-parity:
    bash benchmark/run_comparison.sh
    cargo test --locked --test mgcv_reference -- --ignored --nocapture

# Log-only: Criterion reports a regression but never fails on one.
# Criterion timings against the previous run's baseline.
bench:
    cargo bench --locked --bench derivatives -- --save-baseline current --noise-threshold 0.10

# The wasm bindings under Node.
test-wasm:
    wasm-pack test --node --no-default-features --features wasm --test wasm

# `maturin develop` skips wheel repair, which fails on macOS for the
# openblas to libquadmath chain.
# The Python bindings, built into an isolated venv, under pytest.
test-python:
    uv venv .venv-prepush --quiet --allow-existing
    uv pip install --quiet --python .venv-prepush/bin/python maturin pytest numpy
    VIRTUAL_ENV="$PWD/.venv-prepush" .venv-prepush/bin/maturin develop --release --locked --features python
    .venv-prepush/bin/pytest python/tests -q

# Line coverage over the default backend; writes lcov.info for upload.
coverage:
    cargo llvm-cov --workspace --locked \
        --features openblas,parallel,serialization \
        --ignore-filename-regex '(wasm|python)\.rs$|benchmark/' \
        --lcov --output-path lcov.info \
        --fail-under-lines {{ coverage_floor }}

fmt:
    cargo fmt --all

build:
    cargo build --locked

build-native:
    RUSTFLAGS="-C target-cpu=native" cargo build --release --locked

# wasm-pack overwrites the hand-maintained pkg/README.md and pkg/.gitignore;
# restore both from git after every build.
[doc("wasm-pack build, then restore pkg/README.md and pkg/.gitignore")]
build-wasm:
    wasm-pack build --no-default-features --features wasm
    git checkout -- pkg/README.md pkg/.gitignore
