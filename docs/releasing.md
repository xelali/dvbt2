# Release Preparation

The core library and CLI require Rust 1.88+; `dvbt2-gui` requires Rust 1.95+ and `libmpv`. All automated tests run on synthetic signals or in-memory fixtures.

## Source packages

Each crate uses an explicit Cargo file allowlist excluding local recordings, build outputs, and configuration.

```sh
cargo test --release --workspace --all-features
cargo package --workspace --allow-dirty
```

When publishing to crates.io, publish in dependency order (`cargo publish --dry-run -p NAME` first) and keep crate and internal dependency versions synchronized:

1. `mpegts`, `airspy-net`
2. `teletext`, `mpv-player`, `dvbt2`
3. `dvbt2-cli`
4. `dvbt2-gui`

Before the first release, set the final `repository` URL in each `Cargo.toml` and verify Git author metadata.

## Binary packages

```sh
python3 tools/release.py
python3 tools/release.py --gui
```

`tools/release.py` builds with `--locked`, targets baseline `x86-64` (override via `--target TRIPLE`), strips debug symbols, remaps local build/toolchain paths, and verifies that no local paths remain in the output binaries. Distribute only the verified artifacts under `target/dist/<target>/{cli,gui}/` after smoke-testing on the target system.
