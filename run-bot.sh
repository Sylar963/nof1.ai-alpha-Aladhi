#!/usr/bin/env bash
# Canonical Rust dashboard + manual testnet controls. Never sources .env.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "$ROOT_DIR/rust/.toolchain/cargo/bin/cargo" ]]; then
  export CARGO_HOME="$ROOT_DIR/rust/.toolchain/cargo"
  export RUSTUP_HOME="$ROOT_DIR/rust/.toolchain/rustup"
  export PATH="$CARGO_HOME/bin:$PATH"
fi
cd "$ROOT_DIR/rust"
cargo build --release --locked
mode=serve
case "${1:-}" in
  recorder|dashboard|serve) mode="$1"; shift ;;
esac
bot_args=("$mode")
has_env=false
has_shadow_fee=false
for bot_arg in "$@"; do
  if [[ "$bot_arg" == "--env-file" ]]; then has_env=true; fi
  if [[ "$bot_arg" == "--shadow-taker-fee-bps" ]]; then has_shadow_fee=true; fi
done
if [[ "$mode" != dashboard && "$has_env" == false ]]; then bot_args+=(--env-file "$ROOT_DIR/.env"); fi
# Trader-approved estimate; actual account fees are displayed separately.
if [[ "$mode" != dashboard && "$has_shadow_fee" == false ]]; then bot_args+=(--shadow-taker-fee-bps 5); fi
# Resolve relative runtime paths, including the private key, from the project root.
cd "$ROOT_DIR"
exec "$ROOT_DIR/rust/target/release/paradex-hedger" "${bot_args[@]}" "$@"
