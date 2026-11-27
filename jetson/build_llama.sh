#!/usr/bin/env bash
# Build llama.cpp b12273 + the QACR nested patch + qacr-bench (CPU only), inside the container:
#   bash jetson/build_llama.sh
# Output: .deps-nano/build/bin/{qacr-bench,llama-perplexity,llama-bench}
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=b12273
SHA=33bafe7a2100e7c050b50dcbe6b6f8b1a6bc7f489794ed651d60e2b1a681a01e
D=.deps-nano
mkdir -p "$D/dl" "$D/src"
TGZ="$D/dl/llama.cpp-$TAG.tar.gz"
[ -f "$TGZ" ] || curl -fsSL -o "$TGZ" "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$TAG.tar.gz"
echo "$SHA  $TGZ" | sha256sum -c -
SRC="$D/src/llama.cpp-nested"
if [ ! -f "$SRC/.qacr_patched" ]; then
  rm -rf "$SRC" "$D/src/llama.cpp-$TAG"
  tar -xzf "$TGZ" -C "$D/src"
  mv "$D/src/llama.cpp-$TAG" "$SRC"
  (cd "$SRC" && patch -p2 --forward < ../../../third_party/llama.cpp/qacr-nested.patch)
  touch "$SRC/.qacr_patched"
fi
rm -rf "$SRC/examples/qacr-bench" && cp -r third_party/llama.cpp/qacr-bench "$SRC/examples/"   # always the repo's version
cmake -S "$SRC" -B "$D/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=ON \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DBUILD_SHARED_LIBS=OFF
# 2 parallel jobs: 4 GB of RAM is not enough for 4 parallel compiles of llama.cpp (set JOBS=1 if it still runs out)
cmake --build "$D/build" -j "${JOBS:-2}" --target qacr-bench llama-perplexity llama-bench
ls -la "$D/build/bin"
"$D/build/bin/qacr-bench" 2>&1 | head -3 || true
