#!/bin/sh
# Fails when any workspace dependency, on any target or feature set,
# builds C or C++ code. Tessera is pure Rust apart from GPU kernels.
set -eu

# Crates that drive a C or C++ compiler from a build script.
c_builders='cc|cmake|bindgen|autotools|cxx-build|nasm-rs|openssl-src'

found=$(cargo tree --workspace --all-features --target all -e normal,build,dev \
    --prefix none --format '{p}' --locked |
    awk '{ print $1 }' | sort -u | grep -Ex "$c_builders" || true)

[ -z "$found" ] && exit 0

for name in $found; do
    echo "::error title=C compiler needed::$name builds C code. Tessera must build without a C compiler."
    cargo tree --workspace --all-features --target all -e normal,build,dev --locked -i "$name" | head -n 20
done
exit 1
