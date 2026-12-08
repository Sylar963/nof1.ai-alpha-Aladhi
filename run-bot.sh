#!/usr/bin/env bash
# Canonical Rust observer + browser dashboard launcher. Never sources .env.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "$ROOT_DIR/rust/.toolchain/cargo/bin/cargo" ]]; then
  export CARGO_HOME="$ROOT_DIR/rust/.toolchain/cargo"
  export RUSTUP_HOME="$ROOT_DIR/rust/.toolchain/rustup"
  export PATH="$CARGO_HOME/bin:$PATH"
fi
cd "$ROOT_DIR/rust"
cargo build --release --locked
bot_args=(serve)
has_env=false
for bot_arg in "$@"; do
  if [[ "$bot_arg" == "--env-file" ]]; then has_env=true; fi
done
if [[ "$has_env" == false ]]; then bot_args+=(--env-file "$ROOT_DIR/.env"); fi
# Resolve relative runtime paths, including the private key, from the project root.
cd "$ROOT_DIR"
exec "$ROOT_DIR/rust/target/release/paradex-hedger" "${bot_args[@]}" "$@"
